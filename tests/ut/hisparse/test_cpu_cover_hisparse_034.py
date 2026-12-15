#!/usr/bin/env python3
"""1-card bit-exact functional + HMA-stride + ACLGraph unit test for the vLLM 0.34 HiSparse 1152B
Scheme A (host dynamic UBDMA) pipeline:
  signal_plan_ready_hisparse_kernel (NPU -> mapped Host DDR, 0 D2H)
  -> 8-thread CPU Gather (contiguous 1152 B/row) + 2-stage dynamic aclrtMemcpyAsync (UBDMA)
  -> sparse_kv_scatter_flag_hisparse_1152b_kernel (HMA page-strided scatter into hot.cache)
Tests both Eager and ACLGraph capture/replay with non-contiguous HMA stride (stride(0) > 128*576).
"""
import ctypes as C
import sys
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.hisparse.cpu_cover import fused_sfa_op
from vllm_ascend.hisparse.cpu_cover.layer_poller import (
    bind_layer_poller,
    create_layer_poller,
    load_host_plan,
    park_layer_poller,
)
from vllm_ascend.hisparse.cpu_cover.npu_affinity import gather_cpus, resolve

U64 = C.c_uint64
BLOCK_SIZE = 128
ROW_ELEMS = 576   # 512 latent + 64 RoPE BF16
ROW_BYTES = 1152
NUM_TAILS = 3
BATCH = 4
MAX_COLS = 2048


def main():
    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    torch.manual_seed(20261214)

    # 1. Host caches (3 tail layers, contiguous [host_rows, 576] BF16)
    host_rows_total = 4096
    host_caches = [torch.randn((host_rows_total, ROW_ELEMS), dtype=torch.bfloat16) for _ in range(NUM_TAILS + 1)]

    # 2. HMA-strided HBM hot caches: allocate a slab with 2x page stride to simulate HMA interleaving!
    hot_pages = 32
    hma_factor = 2  # stride(0) = 2 * 128 * 576 -> non-contiguous pages!
    hot_slabs = [torch.zeros((hot_pages * hma_factor, BLOCK_SIZE, ROW_ELEMS), dtype=torch.bfloat16, device=dev)
                 for _ in range(NUM_TAILS + 1)]
    hot_caches = [slab[::hma_factor] for slab in hot_slabs]
    assert hot_caches[1].stride(0) == hma_factor * BLOCK_SIZE * ROW_ELEMS

    # 3. Synthetic descriptors (batch=4, different counts per req, different HMA hot_rows per tail layer)
    counts_cpu = torch.tensor([312, 0, 129, 517], dtype=torch.int32)
    host_rows_cpu = torch.full((BATCH, MAX_COLS), -1, dtype=torch.int32)
    hot_rows_cpus = [torch.full((BATCH, MAX_COLS), -1, dtype=torch.int32) for _ in range(NUM_TAILS)]
    expected_hots = [c.cpu().clone() for c in hot_caches]

    for r in range(BATCH):
        m = int(counts_cpu[r])
        if m == 0:
            continue
        hr = torch.randint(0, host_rows_total, (m,), dtype=torch.int32)
        host_rows_cpu[r, :m] = hr
        for t in range(NUM_TAILS):
            # Each request owns disjoint hot pages (8 pages/req = 1024 slots/req)
            req_slot_base = r * (hot_pages // BATCH) * BLOCK_SIZE
            perm = (req_slot_base + torch.randperm((hot_pages // BATCH) * BLOCK_SIZE)[:m]).to(torch.int32)
            hot_rows_cpus[t][r, :m] = perm
            for i in range(m):
                s = int(hr[i])
                d = int(perm[i])
                expected_hots[t + 1][d // BLOCK_SIZE, d % BLOCK_SIZE] = host_caches[t + 1][s]

    counts = counts_cpu.to(dev)
    host_rows = host_rows_cpu.to(dev)
    hot_rows_list = [x.to(dev) for x in hot_rows_cpus]

    # 4. Setup Plan + 8-thread LayerPoller
    lib = load_host_plan()
    aff = resolve(0)
    cpus = gather_cpus(aff, 8)
    max_rows = BATCH * MAX_COLS
    max_pkt = 64 + ((max_rows * 4 + 63) // 64) * 64 + max_rows * ROW_BYTES + 256
    host_packed = [torch.zeros(max_pkt, dtype=torch.uint8, pin_memory=True) for _ in range(4)]
    dev_staging = [torch.zeros(max_pkt, dtype=torch.uint8, device=dev) for _ in range(4)]

    plan_bytes = 64 + max_rows * (1 + NUM_TAILS) * 4 + 64
    host_plan = torch.zeros(((plan_bytes + 7) // 8,), dtype=torch.int64)
    mapped_ptr = fused_sfa_op.host_register_mapped(host_plan)

    dummy_i32 = torch.zeros((1,), dtype=torch.int32)
    host_ptrs = (U64 * 4)(*(t.data_ptr() for t in host_caches))
    dest_ptrs = (U64 * 4)(*(t.data_ptr() for t in hot_caches))
    staging_ptrs = (U64 * 4)(*(t.data_ptr() for t in dev_staging))
    p_handle = lib.create_plan(
        BATCH, MAX_COLS, 1, 1, BLOCK_SIZE,
        dummy_i32.data_ptr(), dummy_i32.data_ptr(), host_packed[1].data_ptr(),
        host_ptrs, dest_ptrs, staging_ptrs,
    )
    lib.bind_hisparse_1152b(p_handle, NUM_TAILS, host_ptrs)
    lib.bind_packed_layers(p_handle, (U64 * 4)(*(t.data_ptr() for t in host_packed)))
    lib.bind_host_plan_buf(p_handle, host_plan.data_ptr())
    timestamps = (U64 * 24)()
    lib.bind_host_timing(p_handle, timestamps)

    poller = create_layer_poller(lib, 1, cpus)
    bind_layer_poller(lib, poller, [p_handle], [host_plan.data_ptr()])

    # 5. Eager verification
    fused_sfa_op.launch_signal_plan_ready_hisparse(mapped_ptr, counts, host_rows, hot_rows_list, BATCH, MAX_COLS)
    for t in range(1, NUM_TAILS + 1):
        fused_sfa_op.launch_scatter_flag_hisparse_1152b(dev_staging[t], hot_caches[t], BLOCK_SIZE, 64)
    torch.npu.synchronize()

    for t in range(1, NUM_TAILS + 1):
        # Verify BOTH target strided pages AND untouched interleaved HMA pages (must remain 0!)
        diff = (hot_caches[t].cpu().float() - expected_hots[t].float()).abs().max().item()
        other_max = hot_slabs[t][1::hma_factor].cpu().float().abs().max().item()
        print(f"[EAGER tail={t}] HMA_stride_diff={diff:.6f} untouched_hma_pages_max={other_max:.6f}")
        assert diff == 0.0 and other_max == 0.0

    # 6. ACLGraph capture & 10x replay verification
    park_layer_poller(lib, poller)
    empty_pkt = torch.tensor([0, 8, 2, 64, 0, 0, 0, 0, 2], dtype=torch.int64, device=dev).view(torch.uint8)
    for t in (1, 2, 3):
        dev_staging[t][: empty_pkt.numel()].copy_(empty_pkt)
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        fused_sfa_op.launch_signal_plan_ready_hisparse(mapped_ptr, counts, host_rows, hot_rows_list, BATCH, MAX_COLS)
        for t in range(1, NUM_TAILS + 1):
            fused_sfa_op.launch_scatter_flag_hisparse_1152b(dev_staging[t], hot_caches[t], BLOCK_SIZE, 64)
    torch.npu.synchronize()

    # Clear hot caches & staging headers, arm poller, and replay 10x!
    for t in range(1, NUM_TAILS + 1):
        hot_slabs[t].zero_()
        dev_staging[t][:64].zero_()
    torch.npu.synchronize()
    bind_layer_poller(lib, poller, [p_handle], [host_plan.data_ptr()])

    ev0 = torch.npu.Event(enable_timing=True)
    ev1 = torch.npu.Event(enable_timing=True)
    for _ in range(3):
        g.replay()
    torch.npu.synchronize()
    ev0.record()
    for _ in range(10):
        g.replay()
    ev1.record()
    torch.npu.synchronize()
    avg_us = ev0.elapsed_time(ev1) * 1000.0 / 10.0

    for t in range(1, NUM_TAILS + 1):
        diff = (hot_caches[t].cpu().float() - expected_hots[t].float()).abs().max().item()
        other_max = hot_slabs[t][1::hma_factor].cpu().float().abs().max().item()
        print(f"[ACLGRAPH tail={t}] avg_3L={avg_us:.1f}us HMA_stride_diff={diff:.6f} untouched_hma_pages_max={other_max:.6f}")
        assert diff == 0.0 and other_max == 0.0

    park_layer_poller(lib, poller)
    lib.stop_group_poller(poller)
    fused_sfa_op.host_unregister_mapped(host_plan)
    lib.destroy_plan(p_handle)
    print("ALL 0.34 HISPARSE 1152B HMA + UBDMA TESTS PASSED!")


if __name__ == "__main__":
    main()
