"""Noticing failures and deciding what to do about them, as built in Book 8 ch. 13.

Heartbeat: a worker writes its step and the time to a small file, from its training loop. Watchdog: another process
reads those files and names the workers whose step has not advanced for `limit` seconds; a beat that repeats the same
step counts as silence, and a worker that has not beaten yet is allowed `grace` seconds to start. RestartPolicy: how
long to wait before attempt n, exponential with a cap and jitter, and when to stop. rendezvous: processes that want to
train together meet in a directory; each generation closes when max_world have joined, or min_world after `timeout`
seconds, and numbers its members 0 to world - 1; a process that arrives after a generation closed waits for the next
one. Files appear whole and only once (a hard link of a written file), so the protocol needs nothing but a shared file
system.
"""
import json
import os
import random
import time
from pathlib import Path


class Heartbeat:
    """Write {"step", "time"} to `path`, at most once every `every` seconds."""

    def __init__(self, path, every=0.0):
        self.path, self.every, self.last = Path(path), every, float("-inf")

    def beat(self, step):
        now = time.time()
        if now - self.last < self.every:
            return
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"step": step, "time": now}))
        os.replace(tmp, self.path)
        self.last = now


class Watchdog:
    """Watch the heartbeat files `paths`; silent() lists the workers whose step has not changed for `limit` seconds.

    Before a worker's first beat the allowance is `grace` seconds (by default `limit`): starting is slower than a step.
    """

    def __init__(self, paths, limit, grace=None):
        self.paths, self.limit, self.grace = [Path(p) for p in paths], limit, limit if grace is None else grace
        start = time.monotonic()
        self.seen = [(None, start) for _ in self.paths]  # last step read, and when it changed

    def silent(self):
        now, out = time.monotonic(), []
        for i, path in enumerate(self.paths):
            try:
                step = json.loads(path.read_text())["step"]
            except (FileNotFoundError, json.JSONDecodeError):
                step = None
            last, since = self.seen[i]
            if step != last:
                self.seen[i] = (step, now)
            elif now - since > (self.grace if step is None else self.limit):
                out.append(i)
        return out


class RestartPolicy:
    """Wait min(cap, base * 2**attempt) seconds before retry `attempt` (0 for the first), with `jitter` of it random."""

    def __init__(self, max_attempts, base, cap, jitter=1.0, seed=0):
        self.max_attempts, self.base, self.cap, self.jitter = max_attempts, base, cap, jitter
        self.rng = random.Random(seed)

    def next_delay(self, attempt):
        """Seconds to wait before retry `attempt`, or None: the budget is spent, stop and tell someone."""
        if attempt >= self.max_attempts:
            return None
        ceiling = min(self.cap, self.base * 2**attempt)
        return ceiling * (1 - self.jitter + self.jitter * self.rng.random())


def _create(path, text=""):
    """Create `path` holding `text`, whole, if it does not exist; True if this call created it."""
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    tmp.write_text(text)
    try:
        os.link(tmp, path)  # appears with its content, and fails if the name exists
    except FileExistsError:
        return False
    finally:
        tmp.unlink()
    return True


def rendezvous(path, rank_hint, min_world, max_world, timeout, poll=0.01):
    """Join the open generation in directory `path`; return (rank, world, generation) once it closes with us in it."""
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    generation = 0
    while (root / f"gen-{generation}" / "closed").exists():
        generation += 1
    while True:
        gen = root / f"gen-{generation}"
        gen.mkdir(exist_ok=True)
        me = f"join-{rank_hint:04d}-{os.getpid()}"
        _create(gen / me, str(time.time()))
        while not (gen / "closed").exists():
            joined = sorted(p.name for p in gen.iterdir() if p.name.startswith("join-") and not p.name.endswith(".tmp"))
            first = min(float((gen / j).read_text()) for j in joined)
            if len(joined) >= max_world or (len(joined) >= min_world and time.time() - first > timeout):
                _create(gen / "closed", "\n".join(joined[:max_world]))
            else:
                time.sleep(poll)
        members = (gen / "closed").read_text().split("\n")
        if me in members:
            return members.index(me), len(members), generation
        generation += 1  # we arrived too late for this one
