"""vLLM 0.34 / vLLM-Ascend 0.34.0rc1 HiSparse + Recent-Page Echo adapter
using Scheme A (8-thread CPU Gather + 2-stage out-of-graph dynamic UBDMA)
for ShareIndexer tail layers (L+1..3) and native serial hisparse_gather_compact
for standalone / group-leader layers.

Usage:
  --worker-cls worker034_host_ubdma.AsyncHostUbdmaDecodeWorker
"""
import ctypes as C
import os
from types import SimpleNamespace

import torch
import torch_npu
from vllm_ascend.worker.worker import NPUWorker

from vllm_ascend.hisparse.cpu_cover import fused_sfa_op
from vllm_ascend.hisparse.cpu_cover.layer_poller import (
    bind_layer_poller,
    create_layer_poller,
    load_host_plan,
    park_layer_poller,
)
from vllm_ascend.hisparse.cpu_cover.npu_affinity import gather_cpus, resolve

P = C.c_void_p
U64 = C.c_uint64
ROW_BYTES = 1152  # 512 latent + 64 RoPE BF16 contiguous
SCATTER_BLOCKS = 64


class AsyncUbdma034Manager:
    """Process-local manager owning the 8-thread CPU Gather + 1-stream UBDMA poller for 0.34 HiSparse."""

    _instance = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.lib = load_host_plan()
        self.rank = int(os.getenv("RANK", "0"))
        self.local_rank = int(os.getenv("LOCAL_RANK", str(self.rank)))
        self.gather_threads = int(os.getenv("GATHER_THREADS", "8"))
        self.h2d_streams = int(os.getenv("H2D_STREAMS", "1"))
        self.stats_interval = int(os.getenv("KV_UBDMA_STATS_INTERVAL", "0"))
        self.leader_signal_calls = 0
        self.tail_scatter_calls = 0
        aff = resolve(self.local_rank)
        self.cpus = gather_cpus(aff, self.gather_threads)
        self.poller = None
        self.bound = False
        self.bound_count = 0
        self.in_capture_scope = False
        self.pending_leaders = []
        self.groups = []          # list of dict per multi-member ShareIndexer group
        self.group_by_id = {}     # id(index_group) -> group_idx
        self.host_packed = None   # [4] pinned host staging packets
        self.dev_staging = None   # [4] HBM staging packets
        self._empty_ready_pkt = None
        self.max_rows_cap = 0
        self.keepalive = []

    def _ensure_buffers(self, max_rows_cap: int, device):
        if self.dev_staging is not None and max_rows_cap <= self.max_rows_cap:
            return
        self.max_rows_cap = max(max_rows_cap, 8192)
        # Packet: 64B header + 4B*rows dst_rows (64B aligned) + 1152B*rows payload + 128B sentinel margin
        max_pkt = 64 + ((self.max_rows_cap * 4 + 63) // 64) * 64 + self.max_rows_cap * ROW_BYTES + 256
        self.host_packed = [
            torch.zeros(64, dtype=torch.uint8, pin_memory=True),
            torch.zeros(max_pkt, dtype=torch.uint8, pin_memory=True),
            torch.zeros(max_pkt, dtype=torch.uint8, pin_memory=True),
            torch.zeros(max_pkt, dtype=torch.uint8, pin_memory=True),
        ]
        self.dev_staging = [
            torch.zeros(64, dtype=torch.uint8, device=device),
            torch.zeros(max_pkt, dtype=torch.uint8, device=device),
            torch.zeros(max_pkt, dtype=torch.uint8, device=device),
            torch.zeros(max_pkt, dtype=torch.uint8, device=device),
        ]
        # sig=2 empty-ready packet (ResetHiSparseFlagVf preserves sig==2 for capture/warmup safety)
        self._empty_ready_pkt = torch.tensor(
            [0, 8, 2, 64, 0, 0, 0, 0, 2], dtype=torch.int64, device=device
        ).view(torch.uint8)
        for j in (1, 2, 3):
            self.dev_staging[j][: self._empty_ready_pkt.numel()].copy_(self._empty_ready_pkt)

    def register_group(self, index_group, member_caches, max_batch: int, max_cols: int):
        gid = id(index_group)
        if gid in self.group_by_id:
            return self.group_by_id[gid]
        num_tails = len(member_caches) - 1
        assert 1 <= num_tails <= 3, f"Unsupported ShareIndexer group size: {len(member_caches)}"
        device = member_caches[0].runtime.device
        max_rows = max_batch * max_cols
        self._ensure_buffers(max_rows, device)

        # Mapped host_plan_buf: 64B header + (1 + num_tails)*4B * max_rows
        plan_bytes = 64 + max_rows * (1 + num_tails) * 4 + 64
        plan_qwords = (plan_bytes + 7) // 8
        host_plan = torch.zeros((plan_qwords,), dtype=torch.int64)
        mapped_ptr = fused_sfa_op.host_register_mapped(host_plan)

        # Build host_cache pointer array [4] (index 1..num_tails used)
        host_ptrs = [0, 0, 0, 0]
        dest_ptrs = [0, 0, 0, 0]
        for j, mc in enumerate(member_caches):
            host_ptrs[j] = mc.runtime.host_cache.data_ptr()
            dest_ptrs[j] = mc.runtime.hot.cache.data_ptr()

        dummy_i32 = torch.zeros((1,), dtype=torch.int32)
        self.keepalive.append(dummy_i32)
        p_handle = self.lib.create_plan(
            max_batch, max_cols, 1, 1, 128,
            dummy_i32.data_ptr(), dummy_i32.data_ptr(), self.host_packed[1].data_ptr(),
            (U64 * 4)(*host_ptrs), (U64 * 4)(*dest_ptrs),
            (U64 * 4)(*(t.data_ptr() for t in self.dev_staging)),
        )
        self.lib.bind_hisparse_1152b(p_handle, num_tails, (U64 * 4)(*host_ptrs))
        self.lib.bind_packed_layers(p_handle, (U64 * 4)(*(t.data_ptr() for t in self.host_packed)))
        self.lib.bind_host_plan_buf(p_handle, host_plan.data_ptr())
        timestamps = (U64 * 24)()
        self.lib.bind_host_timing(p_handle, timestamps)

        g_idx = len(self.groups)
        self.group_by_id[gid] = g_idx
        self.groups.append({
            "plan_handle": p_handle,
            "host_plan": host_plan,
            "mapped_ptr": mapped_ptr,
            "num_tails": num_tails,
            "timestamps": timestamps,
            "member_caches": member_caches,
        })
        return g_idx

    def register_all_pending(self):
        if not self.pending_leaders:
            return
        for impl in self.pending_leaders:
            cache = impl.hisparse_cache
            members = cache.index_group_caches
            if len(members) <= 1:
                continue
            rt = cache.runtime
            plan = impl.echo.plan
            self.register_group(
                rt.index_group,
                members,
                plan.batch,
                plan.buffers["miss_tokens"].size(1),
            )
        self.pending_leaders.clear()

    def park_for_capture(self):
        if self.poller is not None and self.bound:
            torch.npu.synchronize()
            park_layer_poller(self.lib, self.poller)
            self.bound = False
            self.bound_count = 0
        if self.dev_staging is not None:
            for j in (1, 2, 3):
                self.dev_staging[j][: self._empty_ready_pkt.numel()].copy_(self._empty_ready_pkt)

    def ensure_armed(self):
        if not self.groups or self.in_capture_scope:
            return
        if self.poller is None:
            self.poller = create_layer_poller(self.lib, self.h2d_streams, self.cpus)
        if self.bound and self.bound_count != len(self.groups):
            torch.npu.synchronize()
            park_layer_poller(self.lib, self.poller)
            self.bound = False
            self.bound_count = 0
        if not self.bound:
            # Clear empty-ready sentinel before arming real live UBDMA transfers
            for j in (1, 2, 3):
                self.dev_staging[j][:64].zero_()
            torch.npu.synchronize()
            plans = [g["plan_handle"] for g in self.groups]
            flags = [g["host_plan"].data_ptr() for g in self.groups]
            bind_layer_poller(self.lib, self.poller, plans, flags)
            self.bound = True
            self.bound_count = len(self.groups)

    def close(self):
        if self.poller is not None:
            try:
                if self.bound:
                    torch.npu.synchronize()
                    park_layer_poller(self.lib, self.poller)
                    self.bound = False
            finally:
                self.lib.stop_group_poller(self.poller)
                self.poller = None
        for g in self.groups:
            fused_sfa_op.host_unregister_mapped(g["host_plan"])
            self.lib.destroy_plan(g["plan_handle"])
        self.groups.clear()
        self.group_by_id.clear()


def _make_async_hisparse_impl():
    from integration.ascend034 import RecentHiSparseImpl
    from integration.ascend034_slots import attention_rows, history_rows

    class AsyncHostUbdmaHiSparseImpl(RecentHiSparseImpl):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            cache = self.hisparse_cache
            if not cache.draft_layer and cache.runtime.is_group_leader:
                AsyncUbdma034Manager.get().pending_leaders.append(self)

        def _decode_physical(self, query, rope, logical, m):
            cache = self.hisparse_cache
            if cache.draft_layer:
                return super()._decode_physical(query, rope, logical, m)
            members = cache.index_group_caches
            if len(members) <= 1:
                return super()._decode_physical(query, rope, logical, m)

            rt = cache.runtime
            group = self.echo
            plan = group.plan
            b, n, block = m.num_decodes, m.num_decode_tokens, m.block_size
            owners = m.req_id_per_token[:n].contiguous()
            ends = m.query_start_loc[1:b + 1].contiguous()
            ids = group.request_ids[:b]
            pages = cache.source_block_table[:b]
            host_blocks = rt.host_cache.size(0) // block

            mgr = AsyncUbdma034Manager.get()
            capturing = torch.npu.is_current_stream_capturing()

            if rt.is_group_leader:
                mgr.register_all_pending()
                g_idx = mgr.register_group(
                    rt.index_group,
                    members,
                    plan.batch,
                    plan.buffers["miss_tokens"].size(1),
                )
                if not capturing:
                    mgr.ensure_armed()

                # HMA hot-page invalidation across all group members + Echo plan
                for member in members:
                    member_rt = member.runtime
                    previous = member_rt.echo_hot_pages[:b]
                    current = member_rt.hot_block_table[:b, :previous.size(1)]
                    group.last_ids[:b].masked_fill_((previous != current).any(dim=1), 0)
                    previous.copy_(current)
                positions = m.positions[:n].int()
                group.prepare(
                    logical[:n], ids, owners, ends, positions, positions + 1, pages,
                    SimpleNamespace(block_size=block, host_blocks=host_blocks),
                )

                # Translate host_rows (shared) + hot_rows per layer (HMA-aware per member)
                hot = rt.hot.cache
                hot_table = rt.hot_block_table[:b]
                desc0 = history_rows(plan, b, pages, hot_table, block, host_blocks, hot.size(0))
                tail_hot_rows = []
                for member in members[1:]:
                    mrt = member.runtime
                    desc_j = history_rows(
                        plan, b, pages, mrt.hot_block_table[:b], block, host_blocks, mrt.hot.cache.size(0)
                    )
                    tail_hot_rows.append(desc_j.hot_rows)

                # Wake 8-thread CPU Gather + out-of-graph dynamic UBDMA immediately!
                g_info = mgr.groups[g_idx]
                fused_sfa_op.launch_signal_plan_ready_hisparse(
                    g_info["mapped_ptr"],
                    desc0.counts,
                    desc0.host_rows,
                    tail_hot_rows,
                    b,
                    desc0.host_rows.size(1),
                )
                if not capturing and mgr.stats_interval > 0:
                    mgr.leader_signal_calls += 1
                    if mgr.leader_signal_calls % mgr.stats_interval == 0:
                        print(
                            f"[KV_UBDMA_STATS] rank={mgr.rank} groups={len(mgr.groups)} "
                            f"bound={mgr.bound} leader_signals={mgr.leader_signal_calls} "
                            f"tail_scatters={mgr.tail_scatter_calls}",
                            flush=True,
                        )
                # Leader itself runs native serial hisparse_gather_compact on main stream
                self.load_history(rt, desc0)
                physical = attention_rows(
                    group.slots, owners, hot_table,
                    plan.capacity, block, hot.size(0), plan.batch,
                )
                return self._attention_physical(query[:n], rope[:n], hot, physical, pack_rows=self.rows.pack)
            else:
                # Tail member j in 1..num_tails: wait for 64-bit UBDMA sentinel & scatter 1152B into HMA hot cache
                member_idx = self.index_group_index
                hot = rt.hot.cache
                hot_table = rt.hot_block_table[:b]
                if os.getenv("KV_DEBUG_COMPARE") == "1" and not capturing and not mgr.in_capture_scope:
                    desc_ref = history_rows(plan, b, pages, hot_table, block, host_blocks, hot.size(0))
                    fused_sfa_op.launch_scatter_flag_hisparse_1152b(
                        mgr.dev_staging[member_idx],
                        hot,
                        block_size=block,
                        blocks=SCATTER_BLOCKS,
                    )
                    torch.npu.synchronize()
                    cnt0 = int(desc_ref.counts[0].item())
                    if cnt0 > 0:
                        hr_cpu = desc_ref.host_rows[0, :cnt0].cpu()
                        dr_cpu = desc_ref.hot_rows[0, :cnt0].cpu()
                        valid = (hr_cpu >= 0) & (dr_cpu >= 0)
                        if valid.any():
                            h_idx = hr_cpu[valid].long()
                            d_idx = dr_cpu[valid].long()
                            exp = rt.host_cache[h_idx].view(torch.int16)
                            pages_d = (d_idx // block).to(hot.device)
                            offs_d = (d_idx % block).to(hot.device)
                            got = hot[pages_d, offs_d].cpu().view(torch.int16)
                            bad = (got != exp).any(dim=-1)
                            n_bad = int(bad.sum().item())
                            if n_bad > 0:
                                first_bad = bad.nonzero(as_tuple=False)[:4].squeeze(-1).tolist()
                                pkt_rows = int(mgr.dev_staging[member_idx][:8].view(torch.int64).item())
                                print(
                                    f"[KV_DEBUG_MISMATCH] rank={mgr.rank} member={member_idx} b={b} "
                                    f"cnt0={cnt0} pkt_rows={pkt_rows} n_bad={n_bad}/{int(valid.sum())} "
                                    f"first_bad_i={first_bad} "
                                    f"h_idx={[int(h_idx[i]) for i in first_bad]} "
                                    f"d_idx={[int(d_idx[i]) for i in first_bad]}",
                                    flush=True,
                                )
                else:
                    fused_sfa_op.launch_scatter_flag_hisparse_1152b(
                        mgr.dev_staging[member_idx],
                        hot,
                        block_size=block,
                        blocks=SCATTER_BLOCKS,
                    )
                if not capturing and mgr.stats_interval > 0:
                    mgr.tail_scatter_calls += 1
                physical = attention_rows(
                    group.slots, owners, hot_table,
                    plan.capacity, block, hot.size(0), plan.batch,
                )
                return self._attention_physical(query[:n], rope[:n], hot, physical, pack_rows=self.rows.pack)

    return AsyncHostUbdmaHiSparseImpl


class AsyncHostUbdmaDecodeWorker(NPUWorker):
    """vLLM 0.34 Decode Worker combining Recent-Page Echo + Scheme A Host Dynamic UBDMA."""

    def __init__(self, vllm_config, *args, **kwargs):
        from vllm_ascend.attention import sfa_hisparse
        from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
        from integration.ordered_qli import enable_glm_indexer_c8, install_ordered_qli

        if not hasattr(sfa_hisparse.AscendHiSparseImpl, "_decode_physical") or not vllm_config.attention_config.hisparse_config:
            raise ValueError("Apply integration/patches/ascend034-recent.patch and enable HiSparse")
        if not getattr(vllm_config.attention_config.hisparse_config, "reserve_hot_on_admission", False):
            raise ValueError("Apply vllm034-hot-admission.patch and set reserve_hot_on_admission=true")

        enable_glm_indexer_c8(vllm_config, ascend034=True)
        install_ordered_qli(vllm_config, ascend034=True)
        sfa_hisparse.AscendHiSparseImpl = _make_async_hisparse_impl()

        # Hook ACLGraph capture (park poller & fill empty-ready sentinel BEFORE capture starts)
        # and replay (arm poller automatically before first post-capture replay).
        if not getattr(ModelAclGraphManager, "_async_ubdma_034_hooked", False):
            orig_capture = ModelAclGraphManager.capture
            orig_replay = ModelAclGraphManager.run_fullgraph

            def _wrapped_capture(self_m, *ca, **ckw):
                mgr = AsyncUbdma034Manager.get()
                mgr.in_capture_scope = True
                mgr.park_for_capture()
                try:
                    return orig_capture(self_m, *ca, **ckw)
                finally:
                    mgr.in_capture_scope = False

            def _wrapped_replay(self_m, desc):
                mgr = AsyncUbdma034Manager.get()
                if mgr.groups and (not mgr.bound or mgr.bound_count != len(mgr.groups)):
                    mgr.ensure_armed()
                return orig_replay(self_m, desc)

            ModelAclGraphManager.capture = _wrapped_capture
            ModelAclGraphManager.run_fullgraph = _wrapped_replay
            ModelAclGraphManager._async_ubdma_034_hooked = True

        super().__init__(vllm_config, *args, **kwargs)
