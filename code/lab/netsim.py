"""A flow-level network simulator, as Book 7 ch. 21 builds it: hosts and switches joined by links, each link a
bandwidth and a latency in each direction, and transfers (flows) that share the links they cross max-min fairly.

    from lab.netsim import Network, Flow, simulate, run_phases, GB, gbps
    net = Network()
    net.host("a"); net.host("b"); net.switch("s")
    net.link("a", "s", gbps(400), 1e-6)             # full duplex: each direction has its own 400 Gb/s
    net.link("s", "b", gbps(400), 1e-6)
    r = simulate(net, [Flow("a", "b", 1 * GB)])
    r.finish["f0"]                                  # 2e-6 + 1e9 / 50e9 seconds: latency plus bytes over the bottleneck
    r.time, r.rates[0], r.link_bytes[("s", "b")]
    run_phases(net, [[...flows...], [...]])         # phase k starts when phase k-1 has finished: a collective's steps

What is modelled. A flow moves `nbytes` from `src` to `dst` along a path of directed links (the fewest hops, ties
broken by the order the links were added, unless the flow names its path). While flows are active, every flow gets
its max-min fair rate: no flow can get more without taking from a flow that has less, link by link, as a perfect
congestion control would give (progressive filling). Rates change only when a flow starts or finishes, so the
simulation jumps from event to event and is exact for this model. A flow's time is its start, plus its source host's
software overhead, plus the time to push its bytes at the rates it was given, plus the latencies of its links once.
So a lone flow on a path takes overhead + sum of latencies + nbytes / slowest bandwidth: alpha + n beta, exactly.

What is not. Packets, queues, buffers and drops (a queue never forms: senders are slowed down at once), store and
forward, slow start and real congestion control, retransmissions, the latency of a link paid per message within a
flow, protocol headers, routing that adapts or spreads one flow over several paths, contention inside a host (memory,
PCIe root complexes) unless it is modelled as a link. Nothing here measures anything: bandwidths and latencies come
from the caller, measured or published, and a chapter that uses them names their tier.
"""
from collections import deque
from dataclasses import dataclass

GB = 1e9                                            # bytes; decimal, as link rates are quoted
GiB = 2**30


def gbps(gigabits):
    """A rate quoted in gigabits per second, in bytes per second."""
    return gigabits * 1e9 / 8


@dataclass(frozen=True)
class Link:
    src: str
    dst: str
    bandwidth: float                                # bytes per second, in this direction
    latency: float                                  # seconds


@dataclass
class Flow:
    src: str
    dst: str
    nbytes: float
    start: float = 0.0
    name: str = None
    path: tuple = None                              # node names from src to dst; None: the fewest hops


class Network:
    def __init__(self):
        self.kinds, self.overhead, self.links, self.out = {}, {}, {}, {}

    def host(self, name, overhead=0.0):
        """A node that sends and receives; overhead is the software time a send pays once (seconds)."""
        self._node(name, "host")
        self.overhead[name] = overhead
        return name

    def switch(self, name):
        self._node(name, "switch")
        return name

    def _node(self, name, kind):
        if name in self.kinds:
            raise ValueError(f"node {name!r} exists")
        self.kinds[name], self.out[name] = kind, []

    def link(self, a, b, bandwidth, latency=0.0, duplex=True):
        """A link from a to b, and one from b to a unless duplex is False; each direction has the full bandwidth."""
        for x, y in ((a, b), (b, a)) if duplex else ((a, b),):
            if x not in self.kinds or y not in self.kinds:
                raise ValueError(f"unknown node in link {x!r} -> {y!r}")
            if (x, y) in self.links:
                raise ValueError(f"link {x!r} -> {y!r} exists")
            self.links[x, y] = Link(x, y, float(bandwidth), float(latency))
            self.out[x].append(y)

    def route(self, src, dst):
        """The fewest-hop path as a list of node names, through switches only; ties go to the links added first."""
        return self.shortest_paths(src, dst, limit=1)[0]

    def shortest_paths(self, src, dst, limit=None):
        """Every fewest-hop path from src to dst, through switches only, first the one route() returns, then in the
        order of the links out of each node. A caller that spreads flows over equal paths (as ECMP does) picks here."""
        into = {name: [] for name in self.kinds}
        for a, b in self.links:
            into[b].append(a)
        togo, queue = {dst: 0}, deque([dst])        # hops left to dst, searched backwards
        while queue:
            node = queue.popleft()
            for prev in into[node]:
                if prev not in togo and (prev == src or self.kinds[prev] == "switch"):
                    togo[prev] = togo[node] + 1
                    queue.append(prev)
        if src not in togo or src == dst:
            raise ValueError(f"no path from {src!r} to {dst!r}")
        found, stack = [], [[src]]
        while stack and (limit is None or len(found) < limit):
            path = stack.pop()
            if path[-1] == dst:
                found.append(path)
                continue
            steps = [n for n in self.out[path[-1]] if togo.get(n) == togo[path[-1]] - 1]
            stack.extend([path + [n] for n in reversed(steps)])
        return found

    def path_links(self, path):
        try:
            return [self.links[a, b] for a, b in zip(path, path[1:], strict=False)]
        except KeyError as missing:
            raise ValueError(f"no link {missing.args[0]} on path {path}") from None

    def alpha(self, path):
        """A lone flow's fixed time on this path: the source's overhead and every link's latency."""
        return self.overhead.get(path[0], 0.0) + sum(link.latency for link in self.path_links(path))

    def bottleneck(self, path):
        """The slowest link of a path."""
        return min(self.path_links(path), key=lambda link: link.bandwidth)


def max_min_rates(flows, links_of, capacity):
    """Progressive filling. flows: names; links_of[f]: its links (keys of capacity); capacity: bytes/s per link.
    Returns {flow: rate}: every flow's rate is limited by a link on which it has the largest rate."""
    rates, remaining, frozen = {}, dict(capacity), set()
    users = {link: [] for link in capacity}
    for f in flows:
        for link in links_of[f]:
            users[link].append(f)
    while len(frozen) < len(flows):
        share = {link: remaining[link] / sum(f not in frozen for f in fs)
                 for link, fs in users.items() if any(f not in frozen for f in fs)}
        if not share:                               # flows that cross no link (src == dst) are free
            for f in flows:
                rates.setdefault(f, float("inf"))
            break
        tight = min(share, key=share.get)
        level = share[tight]
        for f in users[tight]:
            if f not in frozen:
                rates[f] = level
                frozen.add(f)
                for link in links_of[f]:
                    remaining[link] -= level
    return rates


@dataclass
class Result:
    finish: dict                                    # flow name -> seconds, its last byte delivered
    rates: list                                     # [(time, {flow: bytes per second})] at every change
    link_bytes: dict                                # (a, b) -> bytes carried
    paths: dict                                     # flow name -> path

    @property
    def time(self):
        return max(self.finish.values(), default=0.0)


def simulate(net, flows, start=0.0):
    """Runs the flows to completion; see the module docstring for the model."""
    flows = [Flow(f.src, f.dst, f.nbytes, start + f.start, f.name or f"f{i}", f.path) for i, f in enumerate(flows)]
    names = [f.name for f in flows]
    if len(set(names)) != len(names):
        raise ValueError("flow names must be unique")
    paths = {f.name: list(f.path) if f.path else net.route(f.src, f.dst) for f in flows}
    links = {f.name: [(a, b) for a, b in zip(paths[f.name], paths[f.name][1:], strict=False)] for f in flows}
    for f in flows:
        net.path_links(paths[f.name])               # raises on a path with a missing link
    capacity = {key: net.links[key].bandwidth for key in net.links}
    ready = {f.name: f.start + net.overhead.get(f.src, 0.0) for f in flows}
    left = {f.name: float(f.nbytes) for f in flows}
    finish, history, carried = {}, [], dict.fromkeys(net.links, 0.0)
    now = min(ready.values(), default=start)
    while left:
        active = [n for n in left if ready[n] <= now]
        used = {key for n in active for key in links[n]}
        rates = max_min_rates(active, {n: links[n] for n in active}, {k: capacity[k] for k in used})
        history.append((now, dict(rates)))
        waiting = [ready[n] for n in left if ready[n] > now]
        steps = {n: left[n] / rates[n] for n in active}
        dt = min(list(steps.values()) + [t - now for t in waiting])
        for n in active:
            done = steps[n] <= dt * (1 + 1e-12)            # this flow's last byte goes in this interval
            moved = left[n] if done else rates[n] * dt
            left[n] -= moved
            for key in links[n]:
                carried[key] += moved
            if done:
                del left[n]
                finish[n] = now + dt + sum(net.links[k].latency for k in links[n])
        now += dt
    return Result(finish, history, {k: v for k, v in carried.items() if v}, paths)


def run_phases(net, phases, start=0.0):
    """Phases of flows, each starting when every flow of the one before has finished (a collective's steps).
    Returns (total seconds, [Result per phase])."""
    results, now = [], start
    for phase in phases:
        result = simulate(net, phase, start=now)
        results.append(result)
        now = result.time if result.finish else now
    return now, results
