"""Place a KV offload worker on CPUs reported by the local Ascend topology."""
import argparse
import ctypes as C
from contextlib import contextmanager
from dataclasses import dataclass
import os
from itertools import combinations
from pathlib import Path
import re
import subprocess
import sys


SYS = Path("/sys/devices/system")


def cpu_list(value):
    cpus = set()
    for field in value.strip().split(","):
        ends = [int(x) for x in field.split("-")]
        cpus.update(range(ends[0], ends[-1] + 1))
    return cpus


def affinity_table():
    result = subprocess.run(["npu-smi", "info", "-t", "topo"], check=True,
                            capture_output=True, text=True, timeout=15,
                            env={**os.environ, "LC_ALL": "C"})
    table = {}
    for line in result.stdout.splitlines():
        match = re.fullmatch(r"\s*NPU(\d+)\s+.*?\s+(\d+(?:-\d+)?(?:,\s*\d+(?:-\d+)?)*)\s*", line)
        if match:
            table[int(match[1])] = cpu_list(match[2])
    return table


def cpu_node(cpu):
    nodes = list((SYS / f"cpu/cpu{cpu}").glob("node[0-9]*"))
    return int(nodes[0].name[4:]) if nodes else -1


def node_distances(nodes):
    try:
        online = sorted(cpu_list((SYS / "node/online").read_text()))
        return {n: dict(zip(online, map(int, (SYS / f"node/node{n}/distance").read_text().split()), strict=True))
                for n in nodes}
    except (OSError, ValueError):
        return {}


def physical_cores(cpus):
    seen = set()
    cores = []
    for cpu in sorted(cpus):
        siblings = (SYS / f"cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        if siblings not in seen:
            seen.add(siblings)
            cores.append(cpu)
    return cores


@dataclass(frozen=True)
class Placement:
    npu: int
    node: int
    socket: int
    cpu: int
    local_cpus: tuple
    source: str
    bind_memory: bool = False


def socket_placements(table, devices, allowed, target):
    """Balance the active NPUs over CPU+memory nodes within each device's socket."""
    cpu_root = SYS / "cpu"
    mems = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                if line.startswith("Mems_allowed_list:"))
    mems = cpu_list(mems)
    nodes = {}
    sockets = {}
    cpu_nodes = {}
    for node in cpu_list((SYS / "node/online").read_text()):
        directory = SYS / f"node/node{node}"
        cpus = (directory / "cpulist").read_text().strip()
        if not cpus:
            continue
        members = cpu_list(cpus)
        cpu_nodes.update((cpu, node) for cpu in members)
        sockets[node] = int((cpu_root / f"cpu{min(members)}/topology/physical_package_id").read_text())
        usable = members & allowed
        if usable and node in mems and re.search(r"MemTotal:\s+[1-9]", (directory / "meminfo").read_text()):
            nodes[node] = usable
    distances = node_distances(sockets)
    assignments = {}
    def direct_nodes(device):
        return {cpu_nodes[c] for c in table.get(device, ()) if c in cpu_nodes}
    target_packages = {sockets[n] for n in direct_nodes(target)}
    if len(target_packages) != 1 or target not in devices:
        raise RuntimeError(f"No unambiguous topology for active NPU {target}")
    for device in sorted(set(devices)):
        direct = direct_nodes(device)
        packages = {sockets[n] for n in direct}
        if packages != target_packages:
            continue
        candidates = [n for n in nodes if sockets[n] in target_packages]
        if not candidates:
            raise RuntimeError(f"No accessible same-socket CPU and memory node for NPU {target}")
        def priority(n):
            distance = min(distances.get(origin, {}).get(n, float("inf")) for origin in direct)
            return (list(assignments.values()).count(n), n not in direct, distance, n)
        assignments[device] = min(candidates, key=priority)
    return assignments, nodes


@contextmanager
def bind_pool_memory(placement):
    """Install a thread-local Linux MPOL_BIND for Host allocation and first touch."""
    if not placement.bind_memory:
        yield
        return
    lib = C.CDLL("libnuma.so.1", use_errno=True)
    word_bits = C.sizeof(C.c_ulong) * 8
    count = max(cpu_list((SYS / "node/possible").read_text())) // word_bits + 1
    Mask = C.c_ulong * count
    previous, selected, mode = Mask(), Mask(), C.c_int()
    selected[placement.node // word_bits] = 1 << (placement.node % word_bits)
    def check(rc, what):
        if rc < 0:
            err = C.get_errno()
            raise OSError(err, f"{what}: {os.strerror(err)}")
    check(lib.get_mempolicy(C.byref(mode), previous, count * word_bits, None, 0), "get_mempolicy")
    check(lib.set_mempolicy(2, selected, count * word_bits), f"MPOL_BIND node {placement.node}")
    try:
        yield
    finally:
        check(lib.set_mempolicy(mode.value, previous if any(previous) else None,
                                count * word_bits if any(previous) else 0), "restore mempolicy")


def resolve(local_rank=0, physical_npu=None):
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    devices = [int(x) for x in visible.split(",") if x.strip()]
    index = 0 if len(devices) == 1 else local_rank
    npu = physical_npu if physical_npu is not None else (devices[index] if devices else local_rank)
    allowed = os.sched_getaffinity(0)
    policy = os.getenv("OFFLOAD_NUMA_POLICY", "auto")
    if policy not in ("auto", "direct", "socket-balanced"):
        raise ValueError(f"Unknown OFFLOAD_NUMA_POLICY={policy}")
    local_world = int(os.getenv("LOCAL_WORLD_SIZE", len(devices) or 1))
    world = int(os.getenv("WORLD_SIZE", local_world))
    balanced = policy == "socket-balanced" or (policy == "auto" and world >= 8)
    try:
        table = affinity_table()
    except (OSError, subprocess.SubprocessError) as exc:
        table = {}
        print(f"Cannot read NPU CPU affinity: {exc}", file=sys.stderr)
    local = sorted(allowed.intersection(table.get(npu, ())))
    override = os.getenv("OFFLOAD_CPU_LIST")
    if override:
        # Values are per local rank, including when each rank sees only one NPU.
        cpu = int(override.split(",")[local_rank])
        if cpu not in allowed:
            raise ValueError(f"CPU {cpu} is outside this rank's allowed CPUs")
        source = "explicit"
    elif balanced:
        rank_map = os.getenv("OFFLOAD_LOCAL_DEVICES")
        if rank_map:
            active = [int(x) for x in rank_map.split(",")]
            if len(set(active)) != local_world or len(active) != local_world or active[local_rank] != npu:
                raise ValueError("OFFLOAD_LOCAL_DEVICES must match physical NPUs in local rank order")
        elif len(devices) == 1 and local_world > 1:
            if local_world != len(table):
                raise ValueError("Set OFFLOAD_LOCAL_DEVICES when ranks see single-card masks on a partial host")
            active = sorted(table)
        else:
            active = devices[:local_world] or list(range(local_world))
        assignments, nodes = socket_placements(table, active, allowed, npu)
        node = assignments[npu]
        peers = sorted(d for d, assigned in assignments.items() if assigned == node)
        cores = physical_cores(nodes[node])
        cpu = cores[((2 * peers.index(npu) + 1) * len(cores)) // (2 * len(peers))]
        local = sorted(nodes[node])
        source = "socket-balanced"
    elif npu in table:
        assignments, nodes = socket_placements(table, [npu], allowed, npu)
        accessible = nodes[assignments[npu]]
        direct = set(local) & accessible
        candidates = sorted(direct or accessible)
        cores = physical_cores(candidates)
        peers = sorted(key for key, cpus in table.items() if cpus == table[npu])
        if devices and len(cores) < len(peers):
            peers = [peer for peer in peers if peer in devices]
        slot = peers.index(npu)
        cpu = cores[((2 * slot + 1) * len(cores)) // (2 * len(peers))]
        source = "npu-smi topo" if direct else "nearest accessible same-socket NUMA node"
        local = candidates
    else:
        # Keep the scheduler's original cpuset when device proximity is unknown.
        return Placement(npu, -1, -1, -1, (), "no accessible topology CPU")
    socket = int((SYS / f"cpu/cpu{cpu}/topology/physical_package_id").read_text())
    return Placement(npu, cpu_node(cpu), socket, cpu, tuple(local), source, True)


def gather_cpus(placement, count):
    """Start at the rank's chosen core and prefer distinct physical cores on its node."""
    lead = placement.cpu
    if count == 1 or lead < 0:
        return (lead,) * count
    allowed = os.sched_getaffinity(0)
    on_node = {c for c in allowed if cpu_node(c) == placement.node}
    nearby = on_node.intersection(placement.local_cpus)
    candidates = nearby if lead in nearby else on_node
    siblings = cpu_list((SYS / f"cpu/cpu{lead}/topology/thread_siblings_list").read_text())
    cores = [c for c in physical_cores(candidates) if c not in siblings]
    order = [lead, *sorted(cores, key=lambda c: (c < lead, c))]
    order.extend(sorted(candidates.difference(order)))
    return tuple(order[i % len(order)] for i in range(count))


def sample_page_nodes(regions, target):
    """Query first/middle/last pages outside the timed loop. Driver VMAs can hide PFNs."""
    page = os.sysconf("SC_PAGE_SIZE")
    pages = sorted({(base + offset) // page for base, size in regions if size
                    for offset in (0, size // 2, size - 1)})
    if not pages:
        return {}
    pointers = (C.c_void_p * len(pages))(*(p * page for p in pages))
    statuses = (C.c_int * len(pages))(*([-1] * len(pages)))
    lib = C.CDLL("libnuma.so.1", use_errno=True)
    if lib.move_pages(0, C.c_ulong(len(pages)), pointers, None, statuses, 0) < 0:
        statuses = [-1] * len(pages)
    counts = {}
    unknown = 0
    pagemap = None
    try:
        pagemap = open("/proc/self/pagemap", "rb", buffering=0)
        block_size = int((SYS / "memory/block_size_bytes").read_text(), 16)
    except OSError:
        block_size = 0
    try:
        for p, node in zip(pages, statuses):
            if node < 0 and block_size:
                try:
                    entry = int.from_bytes(os.pread(pagemap.fileno(), 8, 8 * p), sys.byteorder)
                    pfn = entry & ((1 << 55) - 1)
                    if entry >> 63 and pfn:
                        block = SYS / f"memory/memory{pfn * page // block_size}"
                        owners = list(block.glob("node[0-9]*"))
                        if len(owners) == 1:
                            node = int(owners[0].name[4:])
                except OSError:
                    pass
            if node < 0:
                unknown += 1
            else:
                counts[node] = counts.get(node, 0) + 1
    finally:
        if pagemap is not None:
            pagemap.close()
    return dict(target_node=target, samples=len(pages), by_node=counts, unknown=unknown,
                other_node=sum(n for node, n in counts.items() if node != target))


@contextmanager
def bind_cpu(cpu):
    saved = os.sched_getaffinity(0)
    try:
        if cpu >= 0:
            os.sched_setaffinity(0, {cpu})
        yield
    finally:
        if cpu >= 0:
            os.sched_setaffinity(0, saved)


def nearby_pair(devices):
    if len(set(devices)) != len(devices) or len(devices) < 2:
        raise ValueError("DP2 needs at least two distinct visible NPUs")
    if len(devices) == 2:
        return devices
    try:
        table = affinity_table()
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Cannot rank visible NPU pairs by topology: {exc}", file=sys.stderr)
        return devices[:2]
    allowed = os.sched_getaffinity(0)
    nodes = {d: {cpu_node(c) for c in table.get(d, ())} - {-1} for d in devices}
    distances = node_distances(set().union(*nodes.values()))
    def cost(pair):
        first, second = pair
        distance = min((distances.get(n, {}).get(m, float("inf")) for n in nodes[first] for m in nodes[second]),
                       default=float("inf"))
        inaccessible = sum(not allowed.intersection(table.get(d, ())) for d in pair)
        return distance, inaccessible
    pair = min(combinations(devices, 2), key=cost)
    if cost(pair)[0] == float("inf"):
        print("No usable NUMA distances; preserving the first two visible NPUs", file=sys.stderr)
        return devices[:2]
    return pair


def remote_cpus(ranks):
    """Pick a distinct, allowed core on the other socket for each local control rank."""
    try:
        table = affinity_table()
    except (OSError, subprocess.SubprocessError):
        return []
    allowed = os.sched_getaffinity(0)
    chosen = []
    for rank in range(ranks):
        placement = resolve(rank)
        local = physical_cores(placement.local_cpus)
        if placement.source != "npu-smi topo" or placement.cpu not in local:
            return []
        for cpus in table.values():
            cores = [c for c in physical_cores(allowed.intersection(cpus))
                     if int((SYS / f"cpu/cpu{c}/topology/physical_package_id").read_text()) != placement.socket]
            if not cores:
                continue
            start = local.index(placement.cpu) % len(cores)
            target = next((c for c in cores[start:] + cores[:start] if c not in chosen), None)
            if target is not None:
                chosen.append(target)
                break
        else:
            return []
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--nearby-pair")
    action.add_argument("--remote-cpus", type=int, metavar="LOCAL_RANKS")
    args = parser.parse_args()
    if args.nearby_pair is not None:
        selection = nearby_pair([int(d) for d in args.nearby_pair.split(",")])
    else:
        selection = remote_cpus(args.remote_cpus)
    print(",".join(map(str, selection)))
