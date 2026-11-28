"""A SIMT simulator for Book 7: CUDA's execution model run in Python, which counts and never times.

    from lab.gpusim import Device
    dev = Device()
    x, y = dev.array(np.arange(256, dtype=np.float32)), dev.empty(256)

    def double(t, x, y, n):                   # one call per thread; t is the thread
        i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
        if i < n:
            y[i] = 2 * x[i]

    c = dev.launch(double, 4, 64, x, y, 256)  # a grid of 4 blocks of 64 threads
    dev.to_host(y), c.global_load_sectors     # the result, and what it cost in 32-byte sectors

A kernel is a Python function kernel(t, *args) run once per thread. A kernel that synchronises is a generator:
`yield t.syncthreads()` is __syncthreads(), `yield t.syncwarp()` is __syncwarp(), and `v = yield t.shfl_down(v, d)`
and `v = yield t.shfl_xor(v, m)` are the warp shuffles (a lane whose source is outside the warp keeps its own v, as
in CUDA). t.shared(name, shape, dtype) is the block's __shared__ array (every thread of the block gets the same one),
and t.atomic_add(array, index, value) returns the old value.

What it models. Threads of a block are grouped in warps of 32 by linear thread index (x fastest). Every memory access
is a scalar load or store of one element. Accesses are grouped into warp requests: the k-th access a lane makes on a
given source line belongs to the same request as the k-th access of the other lanes of its warp on that line, which is
how one instruction of a warp issues. A global request moves every 32-byte sector it touches (and touches 128-byte
lines); there is no cache, so every request's sectors count as moved. A shared request is split over 32 banks of
4-byte words; lanes reading the same word share it, and the request takes as many wavefronts as the busiest bank has
distinct words; bank_conflicts counts the wavefronts beyond the first. Instructions are source lines: a lane executes a
line each time Python's tracer reports it; a warp issues a line as often as its busiest lane executes it, so a branch
taken by half the lanes costs the warp the full line with half its lanes idle (simt_efficiency below 1). Only lines
of the kernel's own source file are counted, so helper functions belong in the same file.

What it does not model: time, clocks, caches, latency, registers, scheduling between warps, the memory consistency of
real hardware, or tensor cores. A thread runs until its next yield, so code between barriers runs one thread at a time,
in the order `schedule` sets ("ordered": warp by warp, lane by lane; "reversed"; or an int seed for a shuffled order
each round). A program whose result changes with the schedule has a race, and the race detector says where.

Errors. MemoryFault: an index out of bounds (negative indices are out of bounds too), or device memory touched from the
host outside a launch. BarrierDivergence: threads of a block that do not all reach the same barrier (a barrier in a
branch some threads skip, or threads that exit while others wait), or lanes of a warp that do not all reach the same
shuffle. CUDA calls the first undefined and says such code is likely to hang; gpusim stops and says which threads
waited where. LaunchError: a block or grid shape, or a block's shared memory, outside the spec's limits.

Races. With races=True (the default) every element remembers its last writer and the readers since; two accesses from
different threads to one element, at least one a store, race unless a barrier separates them: a syncthreads of their
block (they are in the same block), or a syncwarp of their warp (they are in the same warp). Atomics never race.
Counters.races counts racing accesses; Counters.race_examples keeps the first five, in words.

Fresh memory is poisoned, as uninitialised memory holds whatever was there: Device.empty and t.shared fill floats with
NaN and integers with their minimum value. Device.zeros gives zeros.

occupancy(CC80, threads, registers, shared) is CUDA's occupancy arithmetic for one SM with the compute capability 8.0
limits of NVIDIA's CUDA C++ Programming Guide (compute capabilities appendix) and Ampere tuning guide: at most 32
blocks, 64 warps and 2,048 threads per SM, 65,536 32-bit registers per SM and at most 255 per thread, 164 KiB of
shared memory per SM, 48 KiB per block without opt-in and 163 KiB with it, 1 KiB reserved per block. Registers are
allocated per warp in units of 256 and shared memory in units of 128 bytes: those two granularities are the CUDA
Occupancy Calculator's, not stated in the guide. SIM's own launch limits are the same as CC80's per-block ones.
"""
import collections
import dataclasses
import inspect
import operator
import random
import sys

import numpy as np

__all__ = ["GPUSpec", "SIM", "CC80", "Dim3", "Device", "DeviceArray", "Counters", "MemoryFault", "BarrierDivergence",
           "LaunchError", "occupancy", "coalescing"]


class MemoryFault(Exception):
    """An access outside an array, or device memory touched from the host."""


class BarrierDivergence(Exception):
    """Threads that do not all reach the same barrier or shuffle."""


class LaunchError(Exception):
    """A launch outside the spec's limits."""


@dataclasses.dataclass(frozen=True)
class GPUSpec:
    name: str = "SIM"
    warp_size: int = 32
    sector_bytes: int = 32
    line_bytes: int = 128
    banks: int = 32
    bank_bytes: int = 4
    max_threads_per_block: int = 1024
    max_block_dims: tuple = (1024, 1024, 64)
    max_grid_dims: tuple = (2**31 - 1, 65535, 65535)
    max_shared_per_block: int = 48 * 1024
    alignment: int = 256  # cudaMalloc returns addresses aligned to at least 256 bytes


SIM = GPUSpec()

CC80 = {"name": "compute capability 8.0", "warp_size": 32, "max_blocks_per_sm": 32, "max_warps_per_sm": 64,
        "max_threads_per_sm": 2048, "max_threads_per_block": 1024, "registers_per_sm": 65536,
        "max_registers_per_thread": 255, "register_unit": 256, "shared_per_sm": 164 * 1024,
        "max_shared_per_block": 48 * 1024, "max_shared_per_block_optin": 163 * 1024, "shared_unit": 128,
        "shared_reserved_per_block": 1024}

Dim3 = collections.namedtuple("Dim3", "x y z")


def _dim3(v, what):
    if isinstance(v, int):
        v = (v,)
    v = tuple(int(a) for a in v)
    if not 1 <= len(v) <= 3 or any(a < 1 for a in v):
        raise LaunchError(f"{what} must be 1 to 3 positive sizes, got {v}")
    return Dim3(*(v + (1, 1))[:3])


def _ceil(a, b):
    return -(-a // b) * b


def occupancy(limits, threads_per_block, registers_per_thread, shared_bytes_per_block):
    """Resident blocks and warps on one SM, and the limit that binds first."""
    L = limits
    if threads_per_block > L["max_threads_per_block"] or registers_per_thread > L["max_registers_per_thread"]:
        raise LaunchError("block too large for these limits")
    if shared_bytes_per_block > L["max_shared_per_block_optin"]:
        raise LaunchError("too much shared memory per block for these limits")
    warps = -(-threads_per_block // L["warp_size"])
    by = {"blocks": L["max_blocks_per_sm"], "warps": L["max_warps_per_sm"] // warps,
          "threads": L["max_threads_per_sm"] // threads_per_block}
    regs_per_block = _ceil(registers_per_thread * L["warp_size"], L["register_unit"]) * warps
    by["registers"] = L["registers_per_sm"] // regs_per_block if regs_per_block else L["max_blocks_per_sm"]
    if shared_bytes_per_block:
        smem = _ceil(shared_bytes_per_block, L["shared_unit"]) + L["shared_reserved_per_block"]
        by["shared"] = L["shared_per_sm"] // smem
    blocks = min(by.values())
    limiter = min(by, key=lambda k: (by[k], list(by).index(k)))
    return {"blocks_per_sm": blocks, "warps_per_sm": blocks * warps,
            "occupancy": blocks * warps / L["max_warps_per_sm"], "limiter": limiter, "by": by}


def coalescing(addresses, size=4, sector_bytes=32):
    """Sectors one warp request touches, given each lane's byte address and the element size."""
    sectors = set()
    for a in addresses:
        sectors.update(range(a // sector_bytes, (a + size - 1) // sector_bytes + 1))
    requested = size * len(addresses)
    return {"sectors": len(sectors), "bytes_requested": requested, "bytes_moved": len(sectors) * sector_bytes,
            "efficiency": requested / (len(sectors) * sector_bytes) if sectors else 0.0}


_FIELDS = ["launches", "blocks", "threads", "warps", "warp_instructions", "thread_instructions",
           "global_load_requests", "global_load_sectors", "global_load_lines", "global_load_bytes",
           "global_store_requests", "global_store_sectors", "global_store_lines", "global_store_bytes",
           "shared_load_requests", "shared_store_requests", "shared_wavefronts", "bank_conflicts",
           "barriers", "warp_syncs", "shuffles", "atomics", "races", "h2d_bytes", "d2h_bytes"]


@dataclasses.dataclass
class Counters:
    """What a launch (or a device, summed) did. Counts, never times."""
    warp_size: int = 32
    sector_bytes: int = 32
    race_examples: list = dataclasses.field(default_factory=list)
    launches: int = 0
    blocks: int = 0
    threads: int = 0
    warps: int = 0
    warp_instructions: int = 0
    thread_instructions: int = 0
    global_load_requests: int = 0
    global_load_sectors: int = 0
    global_load_lines: int = 0
    global_load_bytes: int = 0
    global_store_requests: int = 0
    global_store_sectors: int = 0
    global_store_lines: int = 0
    global_store_bytes: int = 0
    shared_load_requests: int = 0
    shared_store_requests: int = 0
    shared_wavefronts: int = 0
    bank_conflicts: int = 0
    barriers: int = 0
    warp_syncs: int = 0
    shuffles: int = 0
    atomics: int = 0
    races: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0

    @property
    def simt_efficiency(self):
        """Lane-instructions done over lane-slots issued: 1.0 when every lane of every warp did every line."""
        return self.thread_instructions / (self.warp_instructions * self.warp_size) if self.warp_instructions else 0.0

    @property
    def global_bytes_moved(self):
        return (self.global_load_sectors + self.global_store_sectors) * self.sector_bytes

    @property
    def global_bytes_requested(self):
        return self.global_load_bytes + self.global_store_bytes

    @property
    def global_efficiency(self):
        moved = self.global_bytes_moved
        return self.global_bytes_requested / moved if moved else 0.0

    def __add__(self, other):
        out = Counters(self.warp_size, self.sector_bytes, (self.race_examples + other.race_examples)[:5])
        for f in _FIELDS:
            setattr(out, f, getattr(self, f) + getattr(other, f))
        return out

    def as_dict(self):
        d = {f: getattr(self, f) for f in _FIELDS}
        d.update(simt_efficiency=self.simt_efficiency, global_bytes_moved=self.global_bytes_moved,
                 global_efficiency=self.global_efficiency)
        return d

    def report(self, fields=None):
        """One line per field, in a fixed order; floats to three decimals."""
        d = self.as_dict()
        keys = fields or [k for k in d if d[k]]
        width = max(len(k) for k in keys)
        return "\n".join(f"{k:<{width}}  {d[k]:.3f}" if isinstance(d[k], float) else f"{k:<{width}}  {d[k]}"
                         for k in keys)


class _Launch:
    """State of the launch in progress (one at a time)."""
    current = None


class DeviceArray:
    """An array in device memory (space "global") or in a block's shared memory (space "shared")."""

    def __init__(self, data, name, base, space, device, block=None):
        self._data, self.name, self.base, self.space = data, name, base, space
        self._flat = data.reshape(-1)
        self._device, self._block = device, block
        self.shape, self.dtype, self.size, self.nbytes = data.shape, data.dtype, data.size, data.nbytes
        self.itemsize = data.dtype.itemsize
        self._strides = [int(np.prod(data.shape[i + 1:], dtype=np.int64)) for i in range(data.ndim)]

    def __len__(self):
        return self.shape[0]

    def __repr__(self):
        return f"DeviceArray({self.name!r}, {self.space}, shape={self.shape}, dtype={self.dtype})"

    def _flat_index(self, idx):
        if not isinstance(idx, tuple):
            idx = (idx,)
        try:
            idx = tuple(operator.index(i) for i in idx)
        except TypeError:
            raise TypeError(f"{self.name}: a thread reads and writes one element at a time, with integer indices "
                            f"(got {idx!r})") from None
        if len(idx) != len(self.shape) or any(not 0 <= i < n for i, n in zip(idx, self.shape, strict=True)):
            raise MemoryFault(self._where(idx, "out of bounds"))
        return sum(i * s for i, s in zip(idx, self._strides, strict=True)), idx

    def _where(self, idx, what):
        run = _Launch.current
        th = run.thread if run else None
        who = f"thread {th.threadIdx_tuple} of block {th.blockIdx_tuple}" if th else "the host"
        shown = idx[0] if len(idx) == 1 else idx
        return f"{who}: {self.name}[{shown}] is {what} (shape {self.shape})"

    def __getitem__(self, idx):
        flat, idx = self._flat_index(idx)
        _access(self, flat, idx, "load")
        return self._flat[flat]

    def __setitem__(self, idx, value):
        flat, idx = self._flat_index(idx)
        _access(self, flat, idx, "store")
        self._flat[flat] = value


def _access(arr, flat, idx, kind):
    run = _Launch.current
    if run is None or run.thread is None:
        raise MemoryFault(f"the host touched device memory {arr.name}[{idx[0] if len(idx) == 1 else idx}] outside "
                          "a launch: copy it with Device.to_host")
    if arr.space == "shared" and arr._block is not run.block_state:
        raise MemoryFault(f"{arr.name} is the shared memory of another block")
    run.record(arr, flat, idx, kind, sys._getframe(2))


class _Op:
    __slots__ = ("kind", "value", "arg", "site")

    def __init__(self, kind, value=None, arg=None, site=None):
        self.kind, self.value, self.arg, self.site = kind, value, arg, site


def _site(frame):
    return (frame.f_code.co_filename, frame.f_lineno)


class Thread:
    """What a kernel sees as `t`."""

    def __init__(self, block_state, tidx, linear, spec, grid, block):
        self.threadIdx, self.blockIdx, self.blockDim, self.gridDim = tidx, block_state.idx, block, grid
        self.warp_size = spec.warp_size
        self.lane, self.warp = linear % spec.warp_size, linear // spec.warp_size
        self._linear, self._block = linear, block_state
        self.threadIdx_tuple = _shown(tidx, block)
        self.blockIdx_tuple = _shown(block_state.idx, grid)
        self._lines = collections.Counter()
        self._sites = collections.Counter()
        self._gen = None
        self._state, self._op, self._send = "ready", None, None

    def shared(self, name, shape, dtype=np.float32):
        return self._block.shared(name, shape, dtype)

    def syncthreads(self):
        return _Op("sync", site=_site(sys._getframe(1)))

    def syncwarp(self):
        return _Op("syncwarp", site=_site(sys._getframe(1)))

    def shfl_down(self, value, delta):
        return _Op("shfl_down", value, int(delta), _site(sys._getframe(1)))

    def shfl_xor(self, value, mask):
        return _Op("shfl_xor", value, int(mask), _site(sys._getframe(1)))

    def atomic_add(self, arr, idx, value):
        flat, idx = arr._flat_index(idx)
        run = _Launch.current
        run.counters.atomics += 1
        old = arr._flat[flat]
        arr._flat[flat] = old + value
        return old


def _ndim(d):
    return 3 if d.z > 1 else 2 if d.y > 1 else 1


def _shown(idx, dims):
    """An index as CUDA code would print it: a number in a 1-D launch, a tuple otherwise."""
    shown = tuple(idx)[:_ndim(dims)]
    return shown if len(shown) > 1 else shown[0]


class _Block:
    def __init__(self, run, idx):
        self.run, self.idx = run, idx
        self.arrays, self.shared_bytes = {}, 0
        self.epoch = 0
        self.warp_epoch = collections.Counter()

    def shared(self, name, shape, dtype):
        if name in self.arrays:
            return self.arrays[name]
        dtype = np.dtype(dtype)
        data = np.empty(shape, dtype=dtype)
        _poison(data)
        base = _ceil(self.shared_bytes, 16)
        self.shared_bytes = base + data.nbytes
        limit = self.run.spec.max_shared_per_block
        if self.shared_bytes > limit:
            raise LaunchError(f"too much shared memory: {self.shared_bytes:,} bytes per block, limit {limit:,}")
        arr = DeviceArray(data, name, base, "shared", self.run.device, block=self)
        self.arrays[name] = arr
        return arr


def _poison(data):
    if np.issubdtype(data.dtype, np.floating):
        data.fill(np.nan)
    elif np.issubdtype(data.dtype, np.integer):
        data.fill(np.iinfo(data.dtype).min)
    else:
        data.fill(0)


class _Run:
    def __init__(self, device, kernel, grid, block, args, schedule, races, instructions):
        self.device, self.spec, self.kernel, self.grid, self.block = device, device.spec, kernel, grid, block
        self.args, self.schedule, self.races, self.instructions = args, schedule, races, instructions
        self.counters = Counters(self.spec.warp_size, self.spec.sector_bytes)
        self.rng = random.Random(schedule) if isinstance(schedule, int) and not isinstance(schedule, bool) else None
        self.thread, self.block_state = None, None
        self.files = {kernel.__code__.co_filename}
        self.memory = {}  # (array id, flat) -> [last writer, {tid: reader}]

    # ---- memory -------------------------------------------------------------------------------------------------
    def record(self, arr, flat, idx, kind, frame):
        th = self.thread
        line = (frame.f_code, frame.f_lineno)
        k = th._sites[line]
        th._sites[line] += 1
        self.requests[(th.warp, arr.space, kind, line, k)].append((arr.base + flat * arr.itemsize, arr.itemsize))
        if self.races:
            self.check_race(arr, flat, idx, kind, frame.f_lineno)

    def check_race(self, arr, flat, idx, kind, lineno):
        th, b = self.thread, self.block_state
        me = (b.linear, th._linear, b.epoch, th.warp, b.warp_epoch[th.warp], lineno, kind)
        cell = self.memory.setdefault((id(arr), flat), [None, {}])
        others = ([cell[0]] if cell[0] else []) + (list(cell[1].values()) if kind == "store" else [])
        for o in others:
            if o is not None and (o[0], o[1]) != (b.linear, th._linear) and self.unordered(o, me):
                self.counters.races += 1
                if len(self.counters.race_examples) < 5:
                    self.counters.race_examples.append(self.describe(arr, idx, o, me))
                break
        if kind == "store":
            cell[0], cell[1] = me, {}
        else:
            cell[1][(b.linear, th._linear)] = me

    @staticmethod
    def unordered(a, b):
        if a[0] != b[0]:
            return True  # different blocks: nothing orders them
        if a[2] != b[2]:
            return False  # a syncthreads of their block between them
        return not (a[3] == b[3] and a[4] != b[4])  # same warp, a syncwarp between them

    def describe(self, arr, idx, o, me):
        shown = idx[0] if len(idx) == 1 else idx
        verb = {"load": "read", "store": "wrote"}
        return (f"{arr.space} {arr.name}[{shown}]: thread {o[1]} of block {o[0]} {verb[o[6]]} it (line {o[5]}) and "
                f"thread {me[1]} of block {me[0]} {verb[me[6]]} it (line {me[5]}) with no barrier between")

    def settle_requests(self):
        c, spec = self.counters, self.spec
        for (_warp, space, kind, _line, _k), accesses in self.requests.items():
            if space == "global":
                sectors, lines = set(), set()
                for a, size in accesses:
                    sectors.update(range(a // spec.sector_bytes, (a + size - 1) // spec.sector_bytes + 1))
                    lines.update(range(a // spec.line_bytes, (a + size - 1) // spec.line_bytes + 1))
                nbytes = sum(size for _, size in accesses)
                if kind == "load":
                    c.global_load_requests += 1
                    c.global_load_sectors += len(sectors)
                    c.global_load_lines += len(lines)
                    c.global_load_bytes += nbytes
                else:
                    c.global_store_requests += 1
                    c.global_store_sectors += len(sectors)
                    c.global_store_lines += len(lines)
                    c.global_store_bytes += nbytes
            else:
                words = collections.defaultdict(set)
                for a, size in accesses:
                    for w in range(a // spec.bank_bytes, (a + size - 1) // spec.bank_bytes + 1):
                        words[w % spec.banks].add(w)
                wavefronts = max(len(v) for v in words.values())
                if kind == "load":
                    c.shared_load_requests += 1
                else:
                    c.shared_store_requests += 1
                c.shared_wavefronts += wavefronts
                c.bank_conflicts += wavefronts - 1

    # ---- instructions ---------------------------------------------------------------------------------------------
    def tracer(self, frame, event, arg):
        if self.thread is not None and frame.f_code.co_filename in self.files:
            return self.local
        return None

    def local(self, frame, event, arg):
        if event == "line" and self.thread is not None:
            self.thread._lines[(frame.f_code, frame.f_lineno)] += 1
        return self.local

    def settle_instructions(self, warps):
        c = self.counters
        for lanes in warps:
            issued = collections.Counter()
            for th in lanes:
                for line, n in th._lines.items():
                    if n > issued[line]:
                        issued[line] = n
                c.thread_instructions += sum(th._lines.values())
            c.warp_instructions += sum(issued.values())

    # ---- execution ------------------------------------------------------------------------------------------------
    def run(self):
        g = self.grid
        self.counters.launches = 1
        for bz in range(g.z):
            for by in range(g.y):
                for bx in range(g.x):
                    self.run_block(Dim3(bx, by, bz), bx + g.x * (by + g.y * bz))
        return self.counters

    def run_block(self, bidx, linear):
        spec, b = self.spec, self.block
        bs = _Block(self, bidx)
        bs.linear = linear
        self.block_state = bs
        self.requests = collections.defaultdict(list)
        threads = []
        for tz in range(b.z):
            for ty in range(b.y):
                for tx in range(b.x):
                    threads.append(Thread(bs, Dim3(tx, ty, tz), tx + b.x * (ty + b.y * tz), spec, self.grid, b))
        warps = [threads[i:i + spec.warp_size] for i in range(0, len(threads), spec.warp_size)]
        c = self.counters
        c.blocks += 1
        c.threads += len(threads)
        c.warps += len(warps)
        generator = inspect.isgeneratorfunction(self.kernel)
        previous = sys.gettrace()
        if self.instructions:
            sys.settrace(self.tracer)
        try:
            for th in threads:
                if generator:
                    self.thread = th
                    th._gen = self.kernel(th, *self.args)
                    self.thread = None
            if not generator:
                order = self.order(threads)
                for th in order:
                    self.thread = th
                    self.kernel(th, *self.args)
                    self.thread = None
                    th._state = "done"
            else:
                self.schedule_block(threads, warps, bs)
        finally:
            self.thread = None
            if self.instructions:
                sys.settrace(previous)
        if self.instructions:
            self.settle_instructions(warps)
        self.settle_requests()
        self.block_state = None

    def order(self, threads):
        if self.schedule == "ordered":
            return list(threads)
        if self.schedule == "reversed":
            return threads[::-1]
        if self.rng is not None:
            out = list(threads)
            self.rng.shuffle(out)
            return out
        raise LaunchError(f"schedule must be 'ordered', 'reversed' or an int seed, got {self.schedule!r}")

    def step(self, th):
        self.thread = th
        try:
            op = th._gen.send(th._send)
        except StopIteration:
            th._state, th._op = "done", None
            return
        finally:
            self.thread = None
        th._send = None
        if not isinstance(op, _Op):
            raise TypeError(f"a kernel yields only t.syncthreads(), t.syncwarp() or a shuffle, got {op!r}")
        th._op = op
        th._state = "block" if op.kind == "sync" else "warp"

    def schedule_block(self, threads, warps, bs):
        c = self.counters
        while True:
            for th in self.order([t for t in threads if t._state == "ready"]):
                self.step(th)
            released = False
            for lanes in warps:
                waiting = [t for t in lanes if t._state == "warp"]
                if not waiting:
                    continue
                if len(waiting) != len(lanes):
                    if any(t._state == "ready" for t in lanes):
                        continue
                    raise BarrierDivergence(self.stuck(lanes, "warp operation"))
                sites = {(t._op.kind, t._op.site, t._op.arg) for t in lanes}
                if len(sites) != 1:
                    raise BarrierDivergence(self.stuck(lanes, "warp operation"))
                kind = lanes[0]._op.kind
                if kind == "syncwarp":
                    c.warp_syncs += 1
                    bs.warp_epoch[lanes[0].warp] += 1
                    for t in lanes:
                        t._send = None
                else:
                    c.shuffles += 1
                    values = [t._op.value for t in lanes]
                    n = len(lanes)
                    for i, t in enumerate(lanes):
                        src = i + t._op.arg if kind == "shfl_down" else i ^ t._op.arg
                        t._send = values[src] if 0 <= src < n else values[i]
                for t in lanes:
                    t._state, t._op = "ready", None
                released = True
            live = [t for t in threads if t._state != "done"]
            if not live:
                return
            at_barrier = [t for t in live if t._state == "block"]
            if len(at_barrier) == len(threads) and len({t._op.site for t in at_barrier}) == 1:
                c.barriers += 1
                bs.epoch += 1
                for t in at_barrier:
                    t._state, t._op = "ready", None
                released = True
            if not released and not any(t._state == "ready" for t in threads):
                raise BarrierDivergence(self.stuck(threads, "barrier"))

    def stuck(self, threads, what):
        groups = collections.defaultdict(list)
        for t in threads:
            if t._state == "done":
                key = "exited"
            else:
                key = f"wait at line {t._op.site[1]} ({t._op.kind})"
            groups[key].append(t._linear)
        parts = [f"threads {_ranges(v)} {k}" for k, v in sorted(groups.items())]
        where = _shown(self.block_state.idx, self.grid)
        return f"block {where}: threads do not all reach the same {what}: " + "; ".join(parts)


def _ranges(ids):
    ids = sorted(ids)
    out, start, prev = [], ids[0], ids[0]
    for i in ids[1:] + [None]:
        if i is not None and i == prev + 1:
            prev = i
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if i is not None:
            start = prev = i
    return ", ".join(out)


class Device:
    """A simulated GPU: device arrays, transfers and launches. Device.counters sums everything it did."""

    def __init__(self, spec=SIM):
        self.spec = spec
        self.counters = Counters(spec.warp_size, spec.sector_bytes)
        self._next = 0
        self._names = 0

    def _alloc(self, data, name):
        base = _ceil(self._next, self.spec.alignment)
        self._next = base + max(data.nbytes, 1)
        self._names += 1
        return DeviceArray(data, name or f"a{self._names}", base, "global", self)

    def array(self, host, name=None):
        """Copy a host array to the device (cudaMemcpy host to device)."""
        data = np.array(host, copy=True)
        self.counters.h2d_bytes += data.nbytes
        return self._alloc(data, name)

    def empty(self, shape, dtype=np.float32, name=None):
        """Device memory, uninitialised (poisoned)."""
        data = np.empty(shape, dtype=dtype)
        _poison(data)
        return self._alloc(data, name)

    def zeros(self, shape, dtype=np.float32, name=None):
        return self._alloc(np.zeros(shape, dtype=dtype), name)

    def to_host(self, arr):
        """Copy a device array back to the host (cudaMemcpy device to host)."""
        self.counters.d2h_bytes += arr.nbytes
        return arr._data.copy()

    def launch(self, kernel, grid, block, *args, schedule="ordered", races=True, instructions=True):
        """Run kernel over grid x block threads; returns this launch's Counters."""
        if _Launch.current is not None:
            raise LaunchError("a launch from inside a launch")
        g, b, spec = _dim3(grid, "grid"), _dim3(block, "block"), self.spec
        if b.x * b.y * b.z > spec.max_threads_per_block:
            raise LaunchError(f"{b.x * b.y * b.z} threads per block, limit {spec.max_threads_per_block}")
        too_big = any(v > m for v, m in zip(b, spec.max_block_dims, strict=True))
        if too_big or any(v > m for v, m in zip(g, spec.max_grid_dims, strict=True)):
            raise LaunchError(f"block {tuple(b)} or grid {tuple(g)} outside the limits")
        run = _Run(self, kernel, g, b, args, schedule, races, instructions)
        _Launch.current = run
        try:
            counters = run.run()
        finally:
            _Launch.current = None
        self.counters = self.counters + counters
        return counters
