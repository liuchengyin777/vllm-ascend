"""Host plan ABI used by the decode and layer-transfer benchmarks."""
import ctypes as C
import os
from pathlib import Path

P = C.c_void_p
U64 = C.c_uint64


def _resolve_host_plan_so() -> Path:
    env_so = os.getenv("HOST_SCATTER_PLAN_SO")
    if env_so:
        return Path(env_so)
    local_so = Path(__file__).resolve().parent / "lib/libhost_scatter_plan.so"
    if local_so.exists():
        return local_so
    return Path(__file__).resolve().parents[1] / "lib/libhost_scatter_plan.so"


def load_host_plan():
    lib = C.CDLL(str(_resolve_host_plan_so()))
    lib.create_plan.argtypes = [C.c_int] * 5 + [P] * 6
    lib.create_plan.restype = P
    lib.destroy_plan.argtypes = [P]
    lib.snapshot.argtypes = [P] * 3
    lib.bind_host_timing.argtypes = [P, P]
    lib.bind_npu_plan_buffers.argtypes = [P, U64, U64, U64, P]
    lib.bind_flag_and_tail.argtypes = [P, P, P, P, P]
    lib.bind_mtp_shared.argtypes = [P, C.c_int, C.c_int]
    lib.bind_bf16_rope.argtypes = [P, P, P]
    lib.bind_packed_layers.argtypes = [P, P]
    lib.bind_hisparse_1152b.argtypes = [P, C.c_int, P]
    lib.bind_host_plan_buf.argtypes = [P, P]
    lib.bind_fixed_packet_dma.argtypes = [P, C.c_size_t, C.c_size_t, C.POINTER(P)]
    lib.bind_graph_packet.argtypes = [P, P, C.c_size_t]
    lib.create_layer_poller.argtypes = [C.c_int, C.c_int, C.POINTER(C.c_int)]
    lib.create_layer_poller.restype = P
    lib.bind_layer_poller.argtypes = [P, C.c_int, P, P]
    lib.park_layer_poller.argtypes = [P]
    lib.start_layer_poller.argtypes = [C.c_int, P, P, C.c_int, C.c_int]
    lib.start_layer_poller.restype = P
    lib.start_layer_poller_with_gather.argtypes = [C.c_int, P, P, C.c_int, C.c_int, C.POINTER(C.c_int)]
    lib.start_layer_poller_with_gather.restype = P
    lib.layer_poller_gather_rows.argtypes = [P, C.POINTER(U64), C.c_int]
    lib.layer_poller_gather_rows.restype = C.c_int
    lib.stop_group_poller.argtypes = [P]
    lib.stop_group_poller.restype = None
    return lib


def create_layer_poller(lib, streams, cpus):
    cpu_ids = (C.c_int * len(cpus))(*cpus)
    handle = lib.create_layer_poller(streams, len(cpus), cpu_ids)
    if not handle:
        raise RuntimeError(f"Could not initialize KV poller with {len(cpus)} Gather threads and {streams} H2D streams")
    return handle


def bind_layer_poller(lib, handle, plans, flags):
    if len(plans) != len(flags):
        raise ValueError("Each layer group needs one plan and one sequence flag")
    group_array = P * len(plans)
    if lib.bind_layer_poller(handle, len(plans), group_array(*plans), group_array(*flags)) != 0:
        raise RuntimeError("Could not bind KV plans to the idle poller")


def park_layer_poller(lib, handle):
    """Call after the model stream has consumed the batch's staging buffers."""
    if lib.park_layer_poller(handle) != 0:
        raise RuntimeError("Could not drain and park the KV poller")


def start_layer_poller(lib, groups, plans, flags, streams, cpus):
    cpu_ids = (C.c_int * len(cpus))(*cpus)
    handle = lib.start_layer_poller_with_gather(groups, plans, flags, streams, len(cpus), cpu_ids)
    if not handle:
        raise RuntimeError(f"Could not start KV poller with {len(cpus)} Gather threads and {streams} H2D streams")
    return handle


def gather_row_counts(lib, handle, count):
    rows = (U64 * count)()
    if lib.layer_poller_gather_rows(handle, rows, count) != count:
        raise RuntimeError("Gather pool size differs from the requested thread count")
    return list(rows)
