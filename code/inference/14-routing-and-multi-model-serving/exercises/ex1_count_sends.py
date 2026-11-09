"""Exercise 1: least loaded on loads 0.5 s old, counting its own sends since the last read."""
from _sim import p, routers
from lab.servesim import fleet
from lab.trace import poisson_trace

ns = routers()


class Counting(ns["LeastLoaded"]):
    def route(self, req, workers, now):
        loads = self.seen(workers, now)
        k = loads.index(min(loads))
        loads[k] += 1  # what we just sent, until the next read
        return k


makers = {"least loaded, 0.5 s": lambda: ns["LeastLoaded"](0.5), "counting its sends, 0.5 s": lambda: Counting(0.5),
          "two choices, 0.5 s": lambda: ns["TwoChoices"](0.5), "round robin": ns["RoundRobin"]}
print("router                       p99 TTFT (s) at   90    115    130    140 requests/s")
for name, make in makers.items():
    row = [p(fleet(poisson_trace(rate, 60, "chat", "chat", seed=1), make(), ns["GPU"], 16, 32))
           for rate in (90, 115, 130, 140)]
    print(f"{name:28} " + " ".join(f"{x:6.3f}" for x in row))
