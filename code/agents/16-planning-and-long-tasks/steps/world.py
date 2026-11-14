"""Chapter 16's task world, generated and seeded: a release of k modules, each fetched, built
and tested, then one package and one release. A mistake is silent: its record looks done."""
import random


class StepFailed(Exception):
    """A precondition that does not hold: the step did nothing."""


class World:
    def __init__(self, k=10, seed=0, error=0.0, drift=0.0, blocked=(), changes=None):
        rng = random.Random(seed)
        self.mods = [f"m{i:02}" for i in range(1, k + 1)]
        self.deps = {m: sorted(rng.sample(self.mods[:i], min(i, rng.randint(0, 2))))
                     for i, m in enumerate(self.mods)}
        self.version = {m: 1 for m in self.mods}
        self.record = {}  # action -> (source version, time, good)
        self.clock, self.error, self.drift = 0, error, drift
        self.blocked, self.luck = set(blocked), random.Random(f"{seed}:luck")
        self.changes = changes or {}  # {time: module}: a source that changes at that time

    def steps(self):  # the whole task, in an order that respects every dependency
        return [f"{a} {m}" for m in self.mods for a in ("fetch", "build", "test")] + [
            "package", "release"]

    def needs(self, a):
        verb, _, m = a.partition(" ")
        return {"fetch": [],
                "build": [f"fetch {m}"] + [f"build {d}" for d in self.deps.get(m, [])],
                "test": [f"build {m}"], "package": [f"test {x}" for x in self.mods],
                "release": ["package"]}[verb]

    def do(self, a):
        """Run a step. Its precondition is that each prerequisite exists, as make checks for
        files; with chance error the step goes silently wrong; with chance drift, or at a time
        in changes, a source changes."""
        m = a.partition(" ")[2]
        if m in self.blocked:
            raise StepFailed(f"{a}: the source of {m} cannot be found")
        missing = [p for p in self.needs(a) if p not in self.record]
        if missing:
            raise StepFailed(f"{a}: needs {missing[0]}")
        self.clock += 1
        good = self.luck.random() >= self.error
        self.record[a] = (self.version.get(m, 0), self.clock, good)
        changed = self.changes.get(self.clock)
        if self.luck.random() < self.drift:  # the world moves on while the agent works
            changed = self.luck.choice(self.mods)
        if changed:
            self.version[changed] += 1
            return f"{a}: done; notice: the source of {changed} changed"
        return f"{a}: done"

    def stale(self, a, seen=None):
        """True if a's record is missing, wrong, or older than its source or a prerequisite
        (seen: the answers so far)."""
        seen = {} if seen is None else seen
        if a not in seen:
            m, rec = a.partition(" ")[2], self.record.get(a)
            seen[a] = rec is None or not rec[2] or (m and rec[0] != self.version[m]) or any(
                self.stale(p, seen) or self.record[p][1] > rec[1] for p in self.needs(a))
        return seen[a]

    def released(self):  # the release exists and nothing under it is stale: done right
        return not self.stale("release")
