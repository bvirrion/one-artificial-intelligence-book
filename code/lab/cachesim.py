"""A cache simulator, as Book 7 ch. 2 builds it: set-associative caches with LRU replacement, stacked into a hierarchy,
fed a list of byte addresses. It counts; it never times.

    from lab.cachesim import Cache, Hierarchy, laptop
    h = laptop()                                    # this book's laptop: L1 48 KiB 12-way, L2 2 MiB 16-way, L3 24 MiB
    c = h.run(addresses)                            # numpy array or list of byte addresses, in program order
    c["L1"].misses, c["L1"].hit_rate, c.memory_bytes

What is modelled. A cache of `size` bytes holds lines of `line` bytes in `size // (line * ways)` sets; an address goes
to set (address // line) % sets, and a set keeps its `ways` most recently used lines (LRU). A hierarchy looks an
access up in each level in turn until one hits; every level that missed then receives the line (no level is exclusive,
and an eviction from an outer level does not remove the line from inner ones). A write marks the line dirty in the
first level; a dirty line evicted from a level is written back to the next one, and from the last one to memory.
With `prefetch_next=True` a level that misses on line n also brings in line n + 1 if it is absent (a next-line
prefetcher, the simplest kind); prefetched lines are counted apart and are not accesses.

What is not. Time, of any kind; several cores; the real replacement policies of real processors (pseudo-LRU and
adaptive ones); real prefetchers, which follow strides and streams; page translation; accesses that straddle two
lines (an access is charged to the line of its first byte). The counts are those of this model, and a chapter that
compares them with a timed run says so.

Speed: a run of accesses to the line just used is a sure hit in LRU and does not change the state, so it is counted
in one step; other accesses cost about two microseconds each in Python (half a million a second), so keep a
simulated trace under a few million distinct-line accesses.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["Cache", "Hierarchy", "LevelCounts", "Counts", "laptop", "from_sys", "LAPTOP"]

LAPTOP = (("L1", 48 * 1024, 12), ("L2", 2 * 1024 * 1024, 16), ("L3", 24 * 1024 * 1024, 12))  # (name, bytes, ways)
LINE = 64


@dataclass
class LevelCounts:
    """What one level saw: accesses that reached it, hits, misses, write-backs it sent on, prefetches it made."""
    accesses: int = 0
    hits: int = 0
    misses: int = 0
    writebacks: int = 0
    prefetches: int = 0

    @property
    def hit_rate(self):
        return self.hits / self.accesses if self.accesses else 0.0

    @property
    def miss_rate(self):
        return self.misses / self.accesses if self.accesses else 0.0


class Cache:
    """One set-associative LRU cache."""

    def __init__(self, size, line=LINE, ways=8, name="cache", prefetch_next=False):
        if size % (line * ways):
            raise ValueError(f"{name}: size {size} is not a multiple of line x ways = {line * ways}")
        self.size, self.line, self.ways, self.name = size, line, ways, name
        self.sets = size // (line * ways)
        self.prefetch_next = prefetch_next
        self._sets = [[] for _ in range(self.sets)]  # each: line numbers, most recent last
        self._dirty = set()
        self.counts = LevelCounts()

    def __repr__(self):
        kib = self.size // 1024
        return f"Cache({self.name}: {kib} KiB, {self.ways}-way, {self.sets} sets of {self.line}-byte lines)"

    def contains(self, n):
        """Is line number n (address // line) present? Does not count as an access."""
        return n in self._sets[n % self.sets]

    def lookup(self, n):
        """Look line n up; on a hit, make it the most recent. True on a hit. Counts the access."""
        s = self._sets[n % self.sets]
        self.counts.accesses += 1
        if n in s:
            if s[-1] != n:
                s.remove(n)
                s.append(n)
            self.counts.hits += 1
            return True
        self.counts.misses += 1
        return False

    def fill(self, n, dirty=False):
        """Bring line n in as the most recent; return (evicted line or None, whether it was dirty)."""
        s = self._sets[n % self.sets]
        if n in s:
            s.remove(n)
            s.append(n)
            if dirty:
                self._dirty.add(n)
            return None, False
        victim, was_dirty = None, False
        if len(s) == self.ways:
            victim = s.pop(0)
            was_dirty = victim in self._dirty
            self._dirty.discard(victim)
        s.append(n)
        if dirty:
            self._dirty.add(n)
        return victim, was_dirty

    def mark_dirty(self, n):
        self._dirty.add(n)

    def reset(self):
        self._sets = [[] for _ in range(self.sets)]
        self._dirty = set()
        self.counts = LevelCounts()


@dataclass
class Counts:
    """A run's counts: one LevelCounts per level, by name, and the traffic with memory."""
    levels: dict = field(default_factory=dict)
    accesses: int = 0
    memory_reads: int = 0       # lines read from memory (misses of the last level, prefetches included)
    memory_writes: int = 0      # dirty lines written back from the last level
    line: int = LINE

    def __getitem__(self, name):
        return self.levels[name]

    @property
    def memory_bytes(self):
        return (self.memory_reads + self.memory_writes) * self.line

    def report(self):
        rows = [f"{'level':5s} {'accesses':>12s} {'hits':>12s} {'misses':>12s} {'hit rate':>9s}"]
        for name, c in self.levels.items():
            rows.append(f"{name:5s} {c.accesses:12,} {c.hits:12,} {c.misses:12,} {c.hit_rate:9.1%}")
        rows.append(f"memory: {self.memory_reads:,} lines read, {self.memory_writes:,} written")
        return "\n".join(rows)


class Hierarchy:
    """Caches from the closest to the farthest; all share one line size."""

    def __init__(self, caches):
        if len({c.line for c in caches}) != 1:
            raise ValueError("every level of a hierarchy must have the same line size")
        self.caches = list(caches)
        self.line = self.caches[0].line
        self._memory_reads = self._memory_writes = self._accesses = 0

    def __repr__(self):
        return "Hierarchy(" + ", ".join(repr(c) for c in self.caches) + ")"

    def reset(self):
        for c in self.caches:
            c.reset()
        self._memory_reads = self._memory_writes = self._accesses = 0

    def _fill(self, level, n, dirty=False):
        """Put line n into one level; a dirty line it evicts is written back to the next level, or to memory."""
        c = self.caches[level]
        victim, was_dirty = c.fill(n, dirty=dirty)
        if victim is None or not was_dirty:
            return
        c.counts.writebacks += 1
        if level + 1 == len(self.caches):
            self._memory_writes += 1
        elif self.caches[level + 1].contains(victim):
            self.caches[level + 1].mark_dirty(victim)
        else:
            self._fill(level + 1, victim, dirty=True)  # a write-back is not an access of the next level

    def access_line(self, n, write=False):
        """One access to line number n; returns the index of the level that hit, or len(levels) for memory."""
        self._accesses += 1
        hit = len(self.caches)
        for i, c in enumerate(self.caches):
            if c.lookup(n):
                hit = i
                break
            if c.prefetch_next and not c.contains(n + 1):
                c.counts.prefetches += 1
                if not any(d.contains(n + 1) for d in self.caches[i + 1:]):
                    self._memory_reads += 1
                for j in range(i, -1, -1):
                    self._fill(j, n + 1)
        if hit == len(self.caches):
            self._memory_reads += 1
        for i in range(hit - 1, -1, -1):
            self._fill(i, n)
        if write:
            self.caches[0].mark_dirty(n)
        return hit

    def run(self, addresses, writes=None):
        """Feed byte addresses in program order (and, optionally, a parallel boolean array: is it a write?).
        Returns the Counts accumulated since the last reset."""
        lines = np.asarray(addresses, dtype=np.int64) // self.line
        if lines.size:
            w = np.zeros(lines.size, bool) if writes is None else np.asarray(writes, bool)
            # Runs of the same line: the first access goes through the hierarchy, the rest are sure L1 hits.
            starts = np.flatnonzero(np.r_[True, lines[1:] != lines[:-1]])
            ends = np.r_[starts[1:], lines.size]
            any_write = np.logical_or.reduceat(w, starts)
            first = self.caches[0]
            for n, a, b, wr in zip(lines[starts].tolist(), starts.tolist(), ends.tolist(), any_write.tolist(),
                                   strict=True):
                self.access_line(n, write=wr)
                extra = b - a - 1
                if extra:
                    self._accesses += extra
                    first.counts.accesses += extra
                    first.counts.hits += extra
        return self.counts()

    def counts(self):
        return Counts({c.name: LevelCounts(**vars(c.counts)) for c in self.caches}, self._accesses,
                      self._memory_reads, self._memory_writes, self.line)


def laptop(levels=3, prefetch_next=False):
    """This book's laptop's data caches, as /sys reports them for one core (L3 shared by all, here one core's view)."""
    return Hierarchy([Cache(size, LINE, ways, name, prefetch_next) for name, size, ways in LAPTOP[:levels]])


def from_sys(cpu=0, levels=3):
    """The data and unified caches /sys/devices/system/cpu/cpu<cpu>/cache describes, as a Hierarchy."""
    root = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache")
    found = []
    for d in sorted(root.glob("index*")):
        kind = (d / "type").read_text().strip()
        if kind == "Instruction":
            continue
        level = int((d / "level").read_text())
        size = (d / "size").read_text().strip()
        bytes_ = int(size[:-1]) * {"K": 1024, "M": 1024 * 1024}[size[-1]] if size[-1] in "KM" else int(size)
        found.append((level, bytes_, int((d / "ways_of_associativity").read_text()),
                      int((d / "coherency_line_size").read_text())))
    found.sort()
    return Hierarchy([Cache(b, line, ways, f"L{lv}") for lv, b, ways, line in found[:levels]])
