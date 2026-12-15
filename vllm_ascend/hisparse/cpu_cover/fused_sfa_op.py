"""Python wrapper for the direct-launch AscendC fused_scatter_sfa kernel (dav-3510)."""
import ctypes as C
import os
from pathlib import Path
import torch
import torch_npu  # noqa: F401

P = C.c_void_p
U32 = C.c_uint32


def _resolve_fused_lib_path() -> Path:
    env_so = os.getenv("FUSED_SCATTER_SFA_SO")
    if env_so:
        return Path(env_so)
    local_so = Path(__file__).resolve().parent / "lib/libfused_scatter_sfa.so"
    if local_so.exists():
        return local_so
    return Path(__file__).resolve().parent.parent / "lib/libfused_scatter_sfa.so"


_LIB = None
_WORKSPACE_CACHE = {}
_TILING_CACHE = {}
_AIC_CORES = 32  # Ascend 950DT has 32 AIC cores (64 AIV cores in MIX_AIC_1_2)


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = C.CDLL(str(_resolve_fused_lib_path()))
        lib.fused_scatter_sfa_tiling_bytes.argtypes = []
        lib.fused_scatter_sfa_tiling_bytes.restype = C.c_size_t
        lib.fused_scatter_sfa_workspace_bytes.argtypes = [U32, U32, U32]
        lib.fused_scatter_sfa_workspace_bytes.restype = C.c_size_t
        lib.fused_scatter_sfa_fill_tiling.argtypes = [
            P, U32, U32, U32, U32, U32, U32, C.c_float, U32
        ]
        lib.fused_scatter_sfa_fill_tiling.restype = None
        lib.launch_fused_scatter_sfa.argtypes = [U32, P] + [P] * 12
        lib.launch_fused_scatter_sfa.restype = None
        lib.launch_sparse_kv_scatter_flag.argtypes = [U32, P, P, P, P]
        lib.launch_sparse_kv_scatter_flag.restype = None
        lib.launch_sparse_kv_scatter_flag_bf16.argtypes = [U32, P, P, P, P, P]
        lib.launch_sparse_kv_scatter_flag_bf16.restype = None
        lib.launch_fused_scatter_sfa_flag.argtypes = [U32, P] + [P] * 13
        lib.launch_fused_scatter_sfa_flag.restype = None
        lib.host_register_mapped.argtypes = [P, C.c_uint64, C.POINTER(P)]
        lib.host_register_mapped.restype = C.c_int
        lib.host_unregister_mapped.argtypes = [P]
        lib.host_unregister_mapped.restype = C.c_int
        lib.launch_signal_plan_ready.argtypes = [P, P, P, P, P, U32, U32]
        lib.launch_signal_plan_ready.restype = None
        lib.launch_graph_packet_desc.argtypes = [P, P, P, U32, C.c_uint64, C.c_uint64, P, P]
        lib.launch_graph_packet_desc.restype = None
        lib.launch_pack_sparsecopy.argtypes = [U32, P] + [P] * 9 + [U32, U32, U32]
        lib.launch_pack_sparsecopy.restype = None
        lib.launch_build_sparse_copy_desc.argtypes = [P] * 8 + [C.c_uint64] * 4 + [U32] * 4
        lib.launch_build_sparse_copy_desc.restype = None
        lib.launch_signal_plan_ready_hisparse.argtypes = [P] * 7 + [U32] * 3
        lib.launch_signal_plan_ready_hisparse.restype = None
        lib.launch_scatter_flag_hisparse_1152b.argtypes = [U32, P, P, P, C.c_uint64, U32]
        lib.launch_scatter_flag_hisparse_1152b.restype = None
        lib.launch_build_urma_desc_3l_bf16.argtypes = (
            [P] * 5 + [U32] * 5 + [C.c_uint64] * 13
        )
        lib.launch_build_urma_desc_3l_bf16.restype = None
        lib.fused_scatter_sfa_bf16_tiling_bytes.argtypes = []
        lib.fused_scatter_sfa_bf16_tiling_bytes.restype = C.c_size_t
        lib.fused_scatter_sfa_bf16_workspace_bytes.argtypes = [U32]
        lib.fused_scatter_sfa_bf16_workspace_bytes.restype = C.c_size_t
        lib.fused_scatter_sfa_bf16_fill_tiling.argtypes = [
            P, U32, U32, U32, U32, U32, U32, U32, C.c_float, U32, U32
        ]
        lib.fused_scatter_sfa_bf16_fill_tiling.restype = None
        lib.launch_fused_scatter_sfa_flag_bf16.argtypes = [U32, P] + [P] * 12
        lib.launch_fused_scatter_sfa_flag_bf16.restype = None
        _LIB = lib
    return _LIB


def prepare(batch: int, q_seq: int, n1: int, max_block_num: int, block_size: int,
            sparse_block_count: int, scale_value: float, device="npu"):
    """Pre-allocate device tiling and workspace buffers before ACLGraph capture."""
    lib = _get_lib()
    d = torch.device(device)
    dev_idx = d.index if d.index is not None else torch.npu.current_device()
    dev = torch.device("npu", dev_idx)
    ws_key = (dev_idx, _AIC_CORES, n1, q_seq)
    if ws_key not in _WORKSPACE_CACHE:
        ws_bytes = lib.fused_scatter_sfa_workspace_bytes(_AIC_CORES, n1, q_seq)
        _WORKSPACE_CACHE[ws_key] = torch.empty(ws_bytes, dtype=torch.uint8, device=dev)

    t_key = (dev_idx, batch, q_seq, n1, max_block_num, block_size, sparse_block_count, round(float(scale_value), 8))
    if t_key not in _TILING_CACHE:
        t_bytes = lib.fused_scatter_sfa_tiling_bytes()
        host_buf = torch.empty(t_bytes, dtype=torch.uint8)
        lib.fused_scatter_sfa_fill_tiling(
            host_buf.data_ptr(),
            batch, q_seq, n1, max_block_num, block_size, sparse_block_count,
            float(scale_value), _AIC_CORES,
        )
        _TILING_CACHE[t_key] = host_buf.to(dev)
    return _WORKSPACE_CACHE[ws_key], _TILING_CACHE[t_key]


def fused_scatter_sfa(*args, packet: torch.Tensor, cache_base_ptr: int, **kw):
    """Drop-in replacement for torch_npu.npu_kv_quant_sparse_flash_attention with fused AIV scatter."""
    query = args[0] if len(args) > 0 else kw["query"]
    key = args[1] if len(args) > 1 else kw["key"]
    value = args[2] if len(args) > 2 else kw["value"]
    sparse_indices = args[3] if len(args) > 3 else kw["sparse_indices"]
    block_table = kw["block_table"]
    actual_seq_q = kw["actual_seq_lengths_query"]
    actual_seq_kv = kw["actual_seq_lengths_kv"]
    scale_value = float(kw["scale_value"])

    t_len, n1, _ = query.shape
    batch = block_table.shape[0]
    q_seq = t_len // batch
    max_block_num = block_table.shape[1]
    block_size = key.shape[1]
    sparse_block_count = sparse_indices.shape[-1]

    workspace, dev_tiling = prepare(
        batch, q_seq, n1, max_block_num, block_size, sparse_block_count, scale_value, query.device
    )

    out = torch.empty((t_len, n1, 512), dtype=query.dtype, device=query.device)
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_fused_scatter_sfa(
        _AIC_CORES,
        stream,
        packet.data_ptr(),
        cache_base_ptr,
        query.data_ptr(),
        key.data_ptr(),
        value.data_ptr(),
        sparse_indices.data_ptr(),
        block_table.data_ptr(),
        actual_seq_q.data_ptr(),
        actual_seq_kv.data_ptr(),
        out.data_ptr(),
        workspace.data_ptr(),
        dev_tiling.data_ptr(),
    )
    return (out, None, None)


def launch_scatter_flag(ready_flag: torch.Tensor, packet: torch.Tensor, cache_base_ptr: int, blocks: int = 64):
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_sparse_kv_scatter_flag(blocks, stream, ready_flag.data_ptr(), packet.data_ptr(), cache_base_ptr)


def launch_scatter_flag_bf16(
    ready_flag: torch.Tensor,
    packet: torch.Tensor,
    cache_nope_ptr: int,
    cache_rope_ptr: int,
    blocks: int = 64,
):
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_sparse_kv_scatter_flag_bf16(
        blocks, stream, ready_flag.data_ptr(), packet.data_ptr(), cache_nope_ptr, cache_rope_ptr
    )


def host_register_mapped(host_tensor: torch.Tensor) -> int:
    lib = _get_lib()
    dev_ptr = P()
    rc = lib.host_register_mapped(host_tensor.data_ptr(), int(host_tensor.nbytes), C.byref(dev_ptr))
    if rc != 0 or not dev_ptr.value:
        raise RuntimeError(f"aclrtHostRegister(ACL_HOST_REGISTER_MAPPED) failed: rc={rc}")
    return int(dev_ptr.value)


def host_unregister_mapped(host_tensor: torch.Tensor) -> None:
    lib = _get_lib()
    lib.host_unregister_mapped(host_tensor.data_ptr())


def launch_graph_packet_desc(plan, control, tail, packet, empty_packet, src, length):
    _get_lib().launch_graph_packet_desc(torch.npu.current_stream().npu_stream, plan, control,
                                        tail, packet, empty_packet,
                                        src.data_ptr(), length.data_ptr())


def launch_signal_plan_ready(
    host_plan_buf_dev_ptr: int,
    miss_counts: torch.Tensor,
    miss_tokens: torch.Tensor,
    miss_slots: torch.Tensor,
    q_rows: int,
    topk: int,
):
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_signal_plan_ready(
        stream,
        host_plan_buf_dev_ptr,
        miss_counts.data_ptr(),
        miss_tokens.data_ptr(),
        miss_slots.data_ptr(),
        int(q_rows),
        int(topk),
    )


def launch_pack_sparsecopy(
    batch: int,
    miss_counts: torch.Tensor,
    miss_tokens: torch.Tensor,
    miss_slots: torch.Tensor,
    dev_ids: torch.Tensor,
    out_topk_dst: torch.Tensor,
    out_topk_src: torch.Tensor,
    out_topk_miss_counts: torch.Tensor,
    scratch_slot_to_tok: torch.Tensor,
    scratch_offsets: torch.Tensor,
    q_seq: int,
    topk: int,
    plan_cap: int,
):
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_pack_sparsecopy(
        int(batch),
        stream,
        miss_counts.data_ptr(),
        miss_tokens.data_ptr(),
        miss_slots.data_ptr(),
        dev_ids.data_ptr(),
        out_topk_dst.data_ptr(),
        out_topk_src.data_ptr(),
        out_topk_miss_counts.data_ptr(),
        scratch_slot_to_tok.data_ptr(),
        scratch_offsets.data_ptr(),
        int(q_seq),
        int(topk),
        int(plan_cap),
    )


def launch_signal_plan_ready_hisparse(
    host_plan_buf_dev_ptr: int,
    counts: torch.Tensor,
    host_rows: torch.Tensor,
    hot_rows_list: list[torch.Tensor],
    batch: int,
    max_cols: int,
):
    num_tails = len(hot_rows_list)
    assert 1 <= num_tails <= 3, f"num_tails must be 1..3, got {num_tails}"
    p1 = hot_rows_list[0].data_ptr()
    p2 = hot_rows_list[1].data_ptr() if num_tails >= 2 else p1
    p3 = hot_rows_list[2].data_ptr() if num_tails >= 3 else p1
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_signal_plan_ready_hisparse(
        stream,
        host_plan_buf_dev_ptr,
        counts.data_ptr(),
        host_rows.data_ptr(),
        p1,
        p2,
        p3,
        int(batch),
        int(max_cols),
        int(num_tails),
    )


def launch_scatter_flag_hisparse_1152b(
    packet: torch.Tensor,
    hot_cache: torch.Tensor,
    block_size: int = 128,
    blocks: int = 64,
):
    # hot_cache is bfloat16 [hot_blocks, block_size, 576] with HMA stride(0) in bf16 elements.
    # Convert page stride from bf16 elements (2 bytes) to uint32 words (4 bytes).
    hot_page_byte_stride = int(hot_cache.stride(0)) * int(hot_cache.element_size())
    assert hot_page_byte_stride % 4 == 0
    hot_page_word_stride = hot_page_byte_stride // 4
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_scatter_flag_hisparse_1152b(
        int(blocks),
        stream,
        packet.data_ptr(),
        hot_cache.data_ptr(),
        hot_page_word_stride,
        int(block_size),
    )


def launch_build_sparse_copy_desc(
    miss_counts: torch.Tensor,
    miss_tokens: torch.Tensor,
    miss_slots: torch.Tensor,
    out_sources: torch.Tensor,
    out_destinations: torch.Tensor,
    out_lengths: torch.Tensor,
    out_count: torch.Tensor,
    host_nope_base: int,
    host_rope_base: int,
    hbm_nope_base: int,
    hbm_rope_base: int,
    q_rows: int,
    q_seq: int,
    topk: int,
    plan_cap: int,
):
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_build_sparse_copy_desc(
        stream,
        miss_counts.data_ptr(),
        miss_tokens.data_ptr(),
        miss_slots.data_ptr(),
        out_sources.data_ptr(),
        out_destinations.data_ptr(),
        out_lengths.data_ptr(),
        out_count.data_ptr(),
        int(host_nope_base),
        int(host_rope_base),
        int(hbm_nope_base),
        int(hbm_rope_base),
        int(q_rows),
        int(q_seq),
        int(topk),
        int(plan_cap),
    )


def launch_signal_plan_ready_hisparse(
    host_plan_buf_dev_ptr: int,
    counts: torch.Tensor,
    host_rows: torch.Tensor,
    hot_rows_list: list[torch.Tensor],
    batch: int,
    max_cols: int,
):
    num_tails = len(hot_rows_list)
    assert 1 <= num_tails <= 3, f"num_tails must be 1..3, got {num_tails}"
    p1 = hot_rows_list[0].data_ptr()
    p2 = hot_rows_list[1].data_ptr() if num_tails >= 2 else p1
    p3 = hot_rows_list[2].data_ptr() if num_tails >= 3 else p1
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_signal_plan_ready_hisparse(
        stream,
        host_plan_buf_dev_ptr,
        counts.data_ptr(),
        host_rows.data_ptr(),
        p1,
        p2,
        p3,
        int(batch),
        int(max_cols),
        int(num_tails),
    )


def launch_scatter_flag_hisparse_1152b(
    packet: torch.Tensor,
    hot_cache: torch.Tensor,
    block_size: int = 128,
    blocks: int = 64,
):
    # hot_cache is bfloat16 [hot_blocks, block_size, 576] with HMA stride(0) in bf16 elements.
    # Convert page stride from bf16 elements (2 bytes) to uint32 words (4 bytes).
    hot_page_byte_stride = int(hot_cache.stride(0)) * int(hot_cache.element_size())
    assert hot_page_byte_stride % 4 == 0
    hot_page_word_stride = hot_page_byte_stride // 4
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_scatter_flag_hisparse_1152b(
        int(blocks),
        stream,
        packet.data_ptr(),
        hot_cache.data_ptr(),
        hot_page_word_stride,
        int(block_size),
    )


def launch_build_urma_desc_3l_bf16(
    miss_counts: torch.Tensor,
    miss_tokens: torch.Tensor,
    miss_slots: torch.Tensor,
    bank: torch.Tensor,
    q_rows: int,
    q_seq: int,
    topk: int,
    plan_cap: int,
    slots: int,
    packet_stride: int,
    layer_addrs: list[tuple[int, int, int, int]],
):
    """Launch 3-block SIMT URMA descriptor builder for 3 follower layers in parallel."""
    assert len(layer_addrs) == 3, f"Expected 3 follower layer addr tuples, got {len(layer_addrs)}"
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    flat = [int(x) for tup in layer_addrs for x in tup]
    lib.launch_build_urma_desc_3l_bf16(
        stream,
        miss_counts.data_ptr(),
        miss_tokens.data_ptr(),
        miss_slots.data_ptr(),
        bank.data_ptr(),
        int(q_rows),
        int(q_seq),
        int(topk),
        int(plan_cap),
        int(slots),
        int(packet_stride),
        *flat,
    )


def prepare_bf16(
    batch: int,
    q_seq: int,
    n1: int,
    max_block_num: int,
    block_size: int,
    sparse_block_count: int,
    sparse_mode: int,
    scale_value: float,
    key_stride0: int,
    device="npu",
):
    """Pre-allocate device tiling and workspace buffers for BF16 fused_scatter_sfa_flag_bf16."""
    lib = _get_lib()
    d = torch.device(device)
    dev_idx = d.index if d.index is not None else torch.npu.current_device()
    dev = torch.device("npu", dev_idx)
    ws_key = ("bf16", dev_idx, _AIC_CORES)
    if ws_key not in _WORKSPACE_CACHE:
        ws_bytes = lib.fused_scatter_sfa_bf16_workspace_bytes(_AIC_CORES)
        _WORKSPACE_CACHE[ws_key] = torch.empty(ws_bytes, dtype=torch.uint8, device=dev)

    t_key = (
        "bf16", dev_idx, batch, q_seq, n1, max_block_num, block_size,
        sparse_block_count, sparse_mode, round(float(scale_value), 8), int(key_stride0),
    )
    if t_key not in _TILING_CACHE:
        t_bytes = lib.fused_scatter_sfa_bf16_tiling_bytes()
        host_buf = torch.empty(t_bytes, dtype=torch.uint8)
        lib.fused_scatter_sfa_bf16_fill_tiling(
            host_buf.data_ptr(),
            int(batch), int(q_seq), int(n1), int(max_block_num), int(block_size),
            int(sparse_block_count), int(sparse_mode), float(scale_value), int(key_stride0),
            _AIC_CORES,
        )
        _TILING_CACHE[t_key] = host_buf.to(dev)
    return _WORKSPACE_CACHE[ws_key], _TILING_CACHE[t_key]


def fused_scatter_sfa_flag_bf16(
    packet: torch.Tensor,
    query: torch.Tensor,
    query_rope: torch.Tensor,
    key_nope: torch.Tensor,
    key_rope: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor,
    actual_seq_q: torch.Tensor,
    actual_seq_kv: torch.Tensor,
    scale_value: float,
    sparse_mode: int = 3,
):
    """Drop-in replacement for (launch_scatter_flag_bf16 + npu_sparse_flash_attention BF16)."""
    t_len, n1, _ = query.shape
    batch = block_table.shape[0]
    q_seq = t_len // batch
    max_block_num = block_table.shape[1]
    block_size = key_nope.shape[1]
    sparse_block_count = sparse_indices.shape[-1]
    key_stride0 = int(key_nope.stride(0)) // int(key_nope.shape[-1])

    workspace, dev_tiling = prepare_bf16(
        batch, q_seq, n1, max_block_num, block_size, sparse_block_count,
        sparse_mode, scale_value, key_stride0, query.device,
    )
    out = torch.empty((t_len, n1, 512), dtype=query.dtype, device=query.device)
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_fused_scatter_sfa_flag_bf16(
        _AIC_CORES,
        stream,
        packet.data_ptr(),
        query.data_ptr(),
        key_nope.data_ptr(),
        key_rope.data_ptr(),
        query_rope.data_ptr(),
        sparse_indices.data_ptr(),
        block_table.data_ptr(),
        actual_seq_q.data_ptr(),
        actual_seq_kv.data_ptr(),
        out.data_ptr(),
        workspace.data_ptr(),
        dev_tiling.data_ptr(),
    )
    return out


def fused_scatter_sfa_flag(*args, ready_flag: torch.Tensor, packet: torch.Tensor, cache_base_ptr: int, **kw):
    """Drop-in replacement for npu_kv_quant_sparse_flash_attention with HBM flag wait + AIV scatter."""
    query = args[0] if len(args) > 0 else kw["query"]
    key = args[1] if len(args) > 1 else kw["key"]
    value = args[2] if len(args) > 2 else kw["value"]
    sparse_indices = args[3] if len(args) > 3 else kw["sparse_indices"]
    block_table = kw["block_table"]
    actual_seq_q = kw["actual_seq_lengths_query"]
    actual_seq_kv = kw["actual_seq_lengths_kv"]
    scale_value = float(kw["scale_value"])

    t_len, n1, _ = query.shape
    batch = block_table.shape[0]
    q_seq = t_len // batch
    max_block_num = block_table.shape[1]
    block_size = key.shape[1]
    sparse_block_count = sparse_indices.shape[-1]

    workspace, dev_tiling = prepare(
        batch, q_seq, n1, max_block_num, block_size, sparse_block_count, scale_value, query.device
    )

    out = torch.empty((t_len, n1, 512), dtype=query.dtype, device=query.device)
    stream = torch.npu.current_stream().npu_stream
    lib = _get_lib()
    lib.launch_fused_scatter_sfa_flag(
        _AIC_CORES,
        stream,
        ready_flag.data_ptr(),
        packet.data_ptr(),
        cache_base_ptr,
        query.data_ptr(),
        key.data_ptr(),
        value.data_ptr(),
        sparse_indices.data_ptr(),
        block_table.data_ptr(),
        actual_seq_q.data_ptr(),
        actual_seq_kv.data_ptr(),
        out.data_ptr(),
        workspace.data_ptr(),
        dev_tiling.data_ptr(),
    )
    return (out, None, None)
