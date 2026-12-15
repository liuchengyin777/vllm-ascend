# CPU 掩盖方案（Scheme A：Host 动态 UBDMA）整体流程与核心优化创新点总结

> **适用版本**：vLLM `0.34.0` / vLLM-Ascend `0.34.0rc1`（HiSparse + Recent-Page Echo + CANN MegaMoE）及 DirectSlots 架构  
> **硬件平台**：Ascend 950DT + Kunpeng 950（多卡 `DP/EP + TP1 + MTP3 + FULL_DECODE_ONLY ACLGraph`）  
> **核心实现入口**：[worker034_host_ubdma.py](file:///home/z00808392/cpu_cover/sparse_kv_offload_solution_v2_bf16_s2_all_offload_npu_async_graph_h2d/python/worker034_host_ubdma.py)、[host_scatter_plan.cpp](file:///home/z00808392/cpu_cover/sparse_kv_offload_solution_v2_bf16_s2_all_offload_npu_async_graph_h2d/cpu_gather_urma/host_scatter_plan.cpp)、[hisparse_1152b_kernels.asc](file:///home/z00808392/cpu_cover/sparse_kv_offload_solution_v2_bf16_s2_all_offload_npu_async_graph_h2d/npu_scatter_fused/op_kernel/hisparse_1152b_kernels.asc)

---

## 一、背景与核心挑战

在超长上下文（200K+）稀疏注意力大模型（如 GLM-5 / GLM-5.2，采用 ShareIndexer 4 层共享一组 Top-2048 索引）推理中，将全部网络层的历史 KV Cache 卸载至 Host DDR 后，Decode 阶段每步都需要把 Top-2048 命中之外的**历史 miss KV 行**从 Host DDR 搬回 NPU HBM。若采用传统同步/主流串行搬运，面临四大工程瓶颈：

1. **主流串行阻塞**：每层在 Attention 前同步从 Host 拉取 miss KV，搬运耗时直接叠加在关键路径上；
2. **离散小包跨总线效率极低**：单行 KV 仅 `1152 B`（BF16 512 latent + 64 RoPE）且按 token 离散分布，NPU AIV SIMT 核直接跨总线读 Host Mapped DDR 的实测峰值仅 **`8.60 GB/s`**，而同步 `drvMemcpy` / `halMemcpyBatch` 在线程休眠唤醒后极易掉入驱动慢态；
3. **ACLGraph 静态图与动态搬运量的矛盾**：Decode 必须开启 `FULL_DECODE_ONLY` ACLGraph 消除下发开销，但每步每层的 miss 行数高度动态（几百行至数万行）；若强行把 H2D 塞入静态图，只能按最坏容量定长搬运，造成 **50× 以上无效带宽浪费**；
4. **复杂框架约束**：需同时兼容 vLLM 0.34 HiSparse 的 **HMA 非连续页 stride**、**Recent-Page Echo 近期页边界**、**MTP3 多步投机验证与草稿生命周期**，以及单机多卡下的 **NUMA 亲和与 CPU 核数预算**。

**CPU 掩盖方案（Scheme A：图外动态 Host CPU Gather + 两阶段异步 UBDMA）** 的核心思想是：利用 **ShareIndexer 组内 4 层共享同一份 TopK 索引** 的结构红利，在组首层（`L+0`）完成规划后立即异步唤醒 Host 侧常驻多线程池，将尾层（`L+1..L+3`）的离散历史 KV 在 Host DDR 内聚合为连续大包，通过独立 H2D Stream 的 **图外动态变长 UBDMA** 推送至 HBM Staging，与前序层的 `Attention + MegaMoe/FFN` **完全重叠执行**，最终在尾层由轻量 AIV Scatter 核无锁消费并写入真实 `runtime.hot.cache`。

---

## 二、整体架构与端到端执行流程

### 2.1 分层职责划分

| 层次 | 执行路径 | 承担组件 | 设计目的 |
| --- | --- | --- | --- |
| **独立层 / 组首层**（`L0, L1` 及 `L2, L6, L10, L14`） | 原生主流串行 Load | `hisparse_gather_compact` | 组首层无法提前预取，直接走原生路径保证零额外等待 |
| **ShareIndexer 尾层**（`L+1..L+3`，共 12 层/18L，完整 78L 约 50+ 层） | **CPU 掩盖（方案 A）** | `signal_plan_ready_hisparse_kernel` → `GatherPool` → 2-Stage UBDMA → `sparse_kv_scatter_flag_hisparse_1152b_kernel` | 利用前序层计算窗口 100% 掩盖 Host→HBM 搬运 |
| **MTP Draft 层** | 原生框架路径 | 框架自带 `AscendHiSparseImpl` + Draft ACLGraph | 保持与 `01db039` 一致的草稿多 proposal 生命周期，零精度风险 |
| **当前步 KV 与近期页** | 留在 HBM（不进 miss） | `RecentHiSparseImpl`（`T` 临时区 + 128 行近期页） | 仅普通历史 miss 走 CPU 掩盖，彻底消除尾层 D2H 同步依赖 |

### 2.2 端到端数据与控制流

```mermaid
flowchart LR
    subgraph NPU_L0["NPU 主流：组首层 L+0 (ACLGraph 内)"]
        A1["EchoGroup.prepare<br/>区分 T / 近期页 / 历史 Miss"] --> A2["history_rows (L+0..L+3)<br/>计算各层 HMA hot_rows"]
        A2 --> A3["signal_plan_ready_hisparse_kernel<br/>直写 Host Mapped Plan + 递增 seq"]
        A3 --> A4["L+0 原生 hisparse_gather_compact<br/>+ SFA + MegaMoE 计算 (~1.5 ms)"]
    end

    subgraph HOST_CPU["Host CPU 侧（图外常驻线程，与 NPU 并行）"]
        B1["kv-offload Poller 轮询 seq<br/>(零 D2H 拷贝, ~7.8 us)"] --> B2["GatherPool 7-8 线程并行 Gather<br/>冷 DDR 1152B 连续行 -> host_packed"]
        B2 --> B3["写入 64-bit 首尾双哨兵 sig<br/>按实际 bytes 动态组包"]
        B3 --> B4["独立 H2D Stream 两阶段 aclrtMemcpyAsync<br/>Stage1: Body+Tail | Stage2: 64B Header"]
    end

    subgraph NPU_TAIL["NPU 主流：尾层 L+1..L+3 (ACLGraph 内)"]
        C1["sparse_kv_scatter_flag_hisparse_1152b_kernel<br/>轮询 packet[2]==sig 且 packet[tail]==sig"] --> C2["64 AIV 核按 HMA stride(0)<br/>并行 Scatter 写入 runtime.hot.cache"]
        C2 --> C3["SyncAll + 复位 packet[2]=0"] --> C4["原生 SparseFlashAttentionVllm<br/>直接消费真实 hot_cache"]
    end

    A3 -. "Host Mapped 内存写<br/>(无中断/无同步)" .-> B1
    B4 -. "UBDMA 异步写入<br/>dev_staging[1..3]" .-> C1
    A4 --> C1
```

### 2.3 组内 4 层时间线重叠示意

```mermaid
sequenceDiagram
    participant NPU as NPU 主流 (ACLGraph)
    participant CPU as Host Poller + GatherPool (7-8T)
    participant DMA as H2D UBDMA Stream

    NPU->>NPU: L+0 Echo.prepare + history_rows(L+0..3)
    NPU-->>CPU: signal_plan_ready 直写 Host Mapped Plan (seq++)
    par NPU 执行 L+0 计算 (~1.5 ms)
        NPU->>NPU: L+0 Load + SFA + MegaMoE
    and CPU + UBDMA 异步预取 L+1..3
        CPU->>CPU: fetch_hisparse_plan_mapped (~7.8 us)
        CPU->>CPU: GatherPool 并行聚合 L+1 (~90 us)
        CPU->>DMA: 2-Stage UBDMA 提交 L+1 (动态字节数)
        CPU->>CPU: GatherPool 并行聚合 L+2 (~90 us)
        CPU->>DMA: 2-Stage UBDMA 提交 L+2
        CPU->>CPU: GatherPool 并行聚合 L+3 (~90 us)
        CPU->>DMA: 2-Stage UBDMA 提交 L+3
    end
    DMA-->>NPU: dev_staging[1] 双哨兵就绪 (远早于 L+1 到达)
    NPU->>NPU: L+1 Scatter (49~59 us, 零等待) -> SFA -> MegaMoE
    NPU->>NPU: L+2 Scatter (49~59 us, 零等待) -> SFA -> MegaMoE
    NPU->>NPU: L+3 Scatter (49~59 us, 零等待) -> SFA -> MegaMoE
```

---

## 三、九大核心优化点与创新点

### 创新点 1：PlanFetch 零 D2H 同步拷贝（Device 直写 Host Mapped 内存）
- **解决痛点**：早期方案在 Host 侧通过 `drvMemcpy` / `halMemcpyBatch` 同步拉取 `miss_counts / miss_tokens / miss_slots`，不仅增加多次 Host→Driver 往返，在进程间歇休眠后还会掉入 HAL 驱动慢态（单次 D2H 飙升至数百 µs）。
- **核心设计**：利用 `aclrtHostRegister` 将极小的 `host_plan_buf` 注册为 Device 可直写映射内存；由 NPU 侧单核 AIV 算子 `signal_plan_ready_hisparse_kernel` 在片上完成有效项压紧，通过 `asc_stcg` 直接将 `(host_row, hot_row_1..3)` 写入 Host 内存，`PipeBarrier<PIPE_ALL>` 刷出后再原子递增 `host_plan_buf[0]`（`seq`）。
- **实测效果**：D2H 同步 API 调用 **1 → 0**，CPU 侧 `fetch_hisparse_plan_mapped` 实测均值仅 **`7.8 us`**（`max 11.9 us`），彻底消除 D2H 慢态。

### 创新点 2：图外动态变长 UBDMA（Scheme A）破解 ACLGraph 定长放大死结
- **解决痛点**：若把 H2D 放入 ACLGraph（图内定长），每层必须按最坏容量（`max_batch × max_cols × 1152 B`）固定搬运；在 200K `16+16` 稳态下，单步定长 H2D 高达 **`1,776 MiB`**，而实际 miss 仅 **`33.41 MiB`**，产生 **53.2×** 带宽浪费。
- **核心设计**：保持 NPU 全链路（`signal_plan_ready` + `Scatter` + `SFA` + `MegaMoE`）100% 在 `FULL_DECODE_ONLY` ACLGraph 内零开销重放，同时将 **UBDMA 提交保留在 Host 侧独立 H2D Stream 上按本步真实 `packet_bytes` 动态下发**。
- **实测效果**：在 200K DirectSlots 4 档全对比中，图外动态（方案 A）相对图外定长/图内定长吞吐提升 **`+56% ~ +174%`**，相对图内动态 `SparseCopy` 提升 **`+8.1% ~ +20.9%`**，且 `1+0` / `4+4` 档位全 19 层卸载吞吐已逼近全 HBM 基线（仅差 `-1.8% ~ -2.4%`）。

### 创新点 3：两阶段异步 UBDMA + 64-bit 首尾双哨兵无锁同步
- **解决痛点**：传统方案需要额外的 `drvMemcpy(dev_flag)` 通知 NPU 数据就绪（2 次同步调用），且单靠头部标志无法防止 PCIe/UB 通道内 Body 未落盘而 Header 先到达的乱序风险。
- **核心设计**：
  - 将单层数据包封装为统一自描述布局：`64B Header（num_rows, tail_qword_idx, sig, rows_byte_off） + int32 dst_rows[N] + N × 1152B Payload + 8B Tail 哨兵（sig）`，其中 `sig` 单调递增；
  - Host 独立 H2D Stream 严格按顺序异步下发两段 `aclrtMemcpyAsync`：**Stage 1** 搬运 `[64 .. packet_bytes)`（Body + Tail 哨兵），**Stage 2** 搬运 `[0 .. 64)`（64B Header）；
  - NPU 侧 `WaitFlagAndScatterHiSparse1152Vf` 通过 `asc_ldcg` 先轮询 `packet[2] == sig`（非零），再轮询 `packet[tail_qword_idx] == sig`，双重确认全包落盘后才启动并行 Scatter；完成后 `SyncAll` 并由 `block 0` 复位 `packet[2] = 0`。
- **实测效果**：彻底跳过 Host 阻塞等待与中断唤醒路径；在 0.34 `local_bs = 16` Profiling 中，尾层 Scatter 均值仅 **`58.6 us`**（`min 36.2 us, max 90.7 us`），无任何同步气泡或数据竞争。

### 创新点 4：无锁常驻多线程 `GatherPool` + `PacketReadEvents` 流水复用
- **解决痛点**：使用 OpenMP `#pragma omp parallel` 动态创建并行域会引入严重线程调度抖动；循环内原子操作会导致多核 cache-line 乒乓；固定 `host_packed[1..3]` 缓冲区在跨组复用时若未同步前一次异步 H2D 读完成，会覆盖在途数据。
- **核心设计**：
  - 进程启动时一次性创建常驻自旋池 `GatherPool`，各 worker 绑定至独立物理核，采用 `std::atomic` 世代号唤醒与静默分片（`[begin, end)` 零锁、零循环内原子操作）；
  - 借助 `PacketReadEvents`（每块 `host_packed` 绑定一个 `aclrtEvent`），在 `aclrtMemcpyAsync` 后 `aclrtRecordEvent`，下次复用同一缓冲区前仅做轻量 `aclrtEventSynchronize`，保证流水安全且零额外内存拷贝。
- **实测效果**：在 Kunpeng 950 单 NUMA 真实冷 DDR 随机 Gather 测试中，**7–8 线程**即达 **`28.0 ~ 33.3 GB/s` Payload（DDR 双向 `56.1 ~ 66.5 GB/s`）**，200K `local_bs = 16` 稳态单层仅 **`86.6 ~ 102.7 us`**；48 线程冷 DDR 峰值可达 **`115.1 ~ 118.8 GB/s` Payload（DDR 双向 `230.2 ~ 237.6 GB/s`）**。

### 创新点 5：ACLGraph 捕获/重放安全状态机（`sig=2` 空就绪哨兵）
- **解决痛点**：`ModelAclGraphManager.capture()` 内部会连续执行一次 **Eager Warmup** 和一次 **Stream Capture**。若捕获期间 Poller 仍处于武装状态或 `dev_staging` 为全 0，AIV Scatter 核会无限自旋导致建图挂死；若在捕获流中调用 `torch.npu.synchronize()` 则会触发 ACLGraph 非法操作报错。
- **核心设计**：
  - 拦截 `ModelAclGraphManager.capture`，在进入捕获作用域前调用 `park_for_capture()` 停泊 Poller，并向 `dev_staging[1..3]` 写入特殊哨兵 **`sig = 2`（0 行空就绪包）**；
  - `ResetHiSparseFlagVf` 对 `sig == 2` 做特判保留不清空，因此捕获作用域内的 Warmup 与 Graph Capture 均可在 ~1 µs 内无阻塞通过；
  - 拦截 `ModelAclGraphManager.run_fullgraph`（并在 `__init__` 预收集全部组首以兼容 `--enforce-eager`），在首次真实 Decode 前自动清空 `dev_staging[:64]` 并将全部 4 个 ShareIndexer 组一次性绑定至 Poller（`poller->seen[g]` 自动快照当前 `seq`，杜绝误触发）。

### 创新点 6：vLLM 0.34 HiSparse 1152B 连续行 + HMA 非连续页 Stride 原生适配
- **解决痛点**：vLLM 0.34 HiSparse 将 KV 从分离的 K/V 双平面改为 **`1152 B`（512 latent + 64 RoPE BF16）连续行**，且 `runtime.hot.cache` 采用 **HMA（异构内存分配）非连续页 stride**（`hot.stride(0) > block_size × 576`），同时同组各层拥有各自的 `hot_block_table`。
- **核心设计**：
  - 组首层为组内每个尾层分别调用 `history_rows` 计算 HMA 感知的 `hot_rows` 并打包进同一次 `signal_plan_ready_hisparse_kernel`；
  - CPU Gather 直接按 `1152 B` 单次 `memcpy` 聚合连续行（相比旧双平面方案减少一半随机寻址）；
  - NPU 尾层 `sparse_kv_scatter_flag_hisparse_1152b_kernel` 显式传入 `hot_page_word_stride = hot.stride(0) * 2 / 4`，按 `page * hot_page_word_stride + off_in_page * 288` 精准写入真实 `runtime.hot.cache`，随后由原生 `SparseFlashAttentionVllm` 直接消费（**100% 真实数据依赖，拒绝 assumed 假搬运**）。
- **实测效果**：1 卡 2× 非连续 HMA stride 单测（Eager + 10× ACLGraph Replay）`max_diff = 0.000000`；2 卡 `DP2+EP2+MTP3+MegaMoE+ACLGraph` 全链路逐层逐行 `int16` 按位比对 **0 行不一致（100% bit-exact）**。

### 创新点 7：硬件拓扑自感知 NUMA 均衡绑核（零跨 Socket）
- **解决痛点**：硬编码 `(phys_id // 2) % 4` 在实际拓扑（如 NPU 0–3 归属 Socket 1 / NUMA 3、NPU 4–7 归属 Socket 0 / NUMA 1）下会造成 100% 跨 Socket 访存（`distance = 20`）；而全部绑定到直连 NUMA 又会导致单节点内存倾斜与 OOM。
- **核心设计**：启动时通过 `/sys/devices/system/node/node*/distance` 与 NPU 亲和 NUMA 自动发现同 Socket 兄弟节点（`distance <= 15`），将同一 Socket 内的 4 张 NPU 按 **2:2 均匀分配** 至两个同 Socket NUMA 节点，并为每个 DP 分配互不重叠的逻辑核集合（契合单机 8 卡每 DP 24 核预算：1 调度 + 7 Gather + 16 Worker）。

### 创新点 8：去 Tail-D2H 与 Recent-Page Echo 协同
- **核心设计**：与 vLLM 0.34 `RecentHiSparseImpl` 深度协同，当前步新生成的 KV 留在 `T` 临时区，近 128 行留在每请求独立近期页，Host 镜像由框架 `host_mirror` 在 Draft 后异步落盘。CPU 掩盖路径彻底去除冗余的 `tailD2H` 与新 token 识别逻辑，只搬运**真正的普通历史 miss**，大幅降低 Host→HBM 实际流量。

### 创新点 9：CPU + NPU 全链路 MSTX 可观测性体系
- **核心设计**：在 `host_scatter_plan.cpp` 中为 `CPU fetch HiSparse 0.34 plan (mapped)`、`CPU HiSparse async L1/L2/L3` 嵌入原生 MSTX 区间打点，配合 `torch_npu.profiler(mstx=True, ProfilerLevel.Level1)` 与离线子进程 `analyse`，在 MindStudio Insight 单一时间轴上完整对齐 **NPU `signal_plan_ready` → CPU MSTX Gather → `MEMCPY_ASYNC` (UBDMA) → NPU `sparse_kv_scatter` → `SFA / MegaMoE`**，实现掩盖率与气泡的精准量化。

---

## 四、实测数据汇总与关键硬件边界

### 4.1 关键实测成绩总览

| 测试场景 | 基线 / 对照 | CPU 掩盖方案 A（Host 动态 UBDMA） | 核心收益 / 结论 |
| --- | --- | --- | --- |
| **0.14 DirectSlots 200K（`1+0 / 4+4 / 8+8 / 16+16`）** | 图内定长 B / 图外定长 A′ / 图内动态 `graph` | 方案 A（`host`，8T + 1S） | 相对定长方案 **`+56% ~ +174%`**；相对图内动态 `graph` **`+8.1% ~ +20.9%`**；`1+0 / 4+4` 仅差全 HBM **`-2.4% / -1.8%`** |
| **0.34 HiSparse 200K `local_bs = 16`（18L, DP2+EP2+MTP3+MegaMoE）** | 原生 `RecentDecodeWorker`（Wall `59.02 ms` / TPOT `59.07 ms` / TPS `541.75`） | `AsyncHostUbdmaDecodeWorker`（Wall **`58.67 ms`** / TPOT **`58.41 ms`** / TPS **`547.81`**） | 12 尾层 NPU 净降 `-0.20 ms/步`（天花板 `0.99 ms`），TPOT `-1.11%`，TPS `+1.12%`，100% 掩盖无气泡 |
| **0.34 2 卡全链路按位精度（`KV_DEBUG_COMPARE=1`）** | `rt.host_cache` / `hisparse_gather_compact` | `AsyncHostUbdmaDecodeWorker`（12 尾层全量行 `int16` 比对） | **0 行不一致（100% bit-exact）** |

### 4.2 `local_bs = 16` NPU 与 CPU 搬运带宽边界（指导参数选型）

| 搬运组件 | 200K 稳态推荐并行度（`2,500` 行 / `2.88 MB`） | 稳态耗时与带宽 | 高并行收益拐点 | 实测最大带宽（`32,768` 行 / `37.75 MB`） |
| --- | --- | --- | --- | --- |
| **CPU Gather（单 NUMA 冷 DDR）** | **7–8 线程**（最低 4 线程可掩盖） | `86.6–102.7 us` / Payload `28.0–33.3 GB/s` | `≥ 8,192` 行（`≥ 9.4 MB`）时 24–48 线程提速 **1.8×–4.0×** | **Payload `115.1–118.8 GB/s`**（DDR 读写 **`230.2–237.6 GB/s`**） |
| **NPU Scatter（HBM→HBM）** | **32–64 AIV 核**（每核 256 线程） | `49.0–64.3 us` / Payload `44.8–58.7 GB/s` | `≥ 8,192` 行（`≥ 9.4 MB`）时 32→64 核提速 **+65%–+89%** | **Payload `112.00 GB/s`**（HBM 读写 **`224.00 GB/s`**） |
| **NPU AIV 直读（Host→HBM）** | **24–32 AIV 核**（即已饱和） | `511 us` / `5.64 GB/s` | 任意规模 > 32 核收益均 `< 10%` | **`8.60 GB/s`**（明确验证 CPU Gather + UBDMA 路径的带宽优势） |

---

## 五、后续演进方向

1. **78 层完整模型（8 卡 DP8 + EP8 + TP1 + MTP3）验证**：在 78 层完整权重下，ShareIndexer 尾层数较 18 层放大 **4.3 倍**，尾层搬运掩盖的端到端 TPOT 收益将同步放大；
2. **优化 0.34 最大单点瓶颈 `_pack_selected`**：在 0.34 200K `local_bs = 16` Profiling 中，Triton `_pack_selected` 单步耗时高达 **`14.8 ms`**（占 Target 整步 **33%**），与 `MegaMoE`（`16.1 ms`）并列为绝对瓶颈，将其与 Scatter 或 SFA 融合/向量化优化可带来数量级更高的端到端收益；
3. **Scatter 核升级为 UB 向量块搬运**：当前 `sparse_kv_scatter_flag_hisparse_1152b_kernel` 采用 4B SIMT `asc_ldcg/asc_stcg`，64 核达 `224 GB/s` 双向带宽；改用 MTE2/MTE3 UB 块搬运后，可用更少 AIV 核打满 HBM 带宽并进一步压缩尾层 Scatter 耗时。
