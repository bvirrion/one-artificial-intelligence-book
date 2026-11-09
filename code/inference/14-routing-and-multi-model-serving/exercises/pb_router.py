"""Weekend problem: how stale is too stale, the rules against load, and the simulator against the laptop."""
from _sim import LAPTOP, bimodal, p, routers
from lab.servesim import Cost, fleet
from lab.trace import poisson_trace

ns = routers()
PER_WORKER = 130 / 16  # requests a second per worker, as at 130 for sixteen: about 90 % of capacity
AGES = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)

print("== Part I: the age at which least loaded passes round robin, 130/16 requests a second per worker")
for n in (4, 16, 64):
    rate = PER_WORKER * n
    trace = poisson_trace(rate, 60, "chat", "chat", seed=1)
    rr = p(fleet(trace, ns["RoundRobin"](), ns["GPU"], n, 32))
    worse = next((age for age in AGES if p(fleet(trace, ns["LeastLoaded"](age), ns["GPU"], n, 32)) > rr), None)
    fresh = p(fleet(trace, ns["LeastLoaded"](), ns["GPU"], n, 32))
    line = f"{n:3} workers, {rate:5.0f}/s: round robin {rr:.3f} s, fresh least loaded {fresh:.3f} s;"
    if worse is None:
        print(line + " never worse within 0.5 s")
    else:
        print(line + f" worse from {worse * 1000:g} ms, {rate * worse:.1f} requests to the fleet,"
              f" {PER_WORKER * worse:.2f} per worker")

print("== Part II: p99 TTFT (s) against load, loads 0.1 s old")
makers = {"round robin": ns["RoundRobin"], "least loaded, fresh": ns["LeastLoaded"],
          "least loaded, 0.1 s": lambda: ns["LeastLoaded"](0.1), "two choices, 0.1 s": lambda: ns["TwoChoices"](0.1)}
rates = (60, 90, 115, 130, 140, 145)
print("router                 " + "".join(f"{r:8}" for r in rates))
for name, make in makers.items():
    row = [p(fleet(poisson_trace(r, 60, "chat", "chat", seed=1), make(), ns["GPU"], 16, 32)) for r in rates]
    print(f"{name:22} " + "".join(f"{x:8.3f}" for x in row))

print("== Part III: s05's two workers in the simulator, chapter 9's laptop constants")
trace = bimodal(48.0)
for name, make in (("round robin", ns["RoundRobin"]), ("less loaded of the two", ns["LeastLoaded"])):
    records = fleet(trace, make(), Cost(*LAPTOP), 2, 4)
    print(f"{name:22} p50 {1000 * p(records, 50):6.1f} ms  p90 {1000 * p(records, 90):6.1f} ms"
          f"  p99 {1000 * p(records):6.1f} ms")
