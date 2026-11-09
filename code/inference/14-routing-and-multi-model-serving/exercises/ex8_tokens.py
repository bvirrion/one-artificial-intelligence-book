"""Exercise 8: least loaded by requests against least loaded by tokens still to process, on s05's trace."""
from _sim import LAPTOP, bimodal, p, routers
from lab.servesim import Cost, fleet
from lab.trace import poisson_trace

ns = routers()


class Tokens:
    """The worker with the fewest tokens still to process: the prompts waiting, and the outputs left to write,
    known exactly (oracle) or guessed as the mean output of the trace (estimate)."""

    def __init__(self, guess=None):
        self.guess = guess

    def left(self, w):
        out = (lambda r: self.guess) if self.guess else (lambda r: r.output)
        waiting = sum(w.trace[i].prompt + out(w.trace[i]) for i in w.waiting)
        return waiting + sum(max(0, out(r) - len(r.times)) for r in w.running)

    def route(self, req, workers, now):
        return min(range(len(workers)), key=lambda k: self.left(workers[k]))


def table(cost, workers, slots, traces):
    mean = sum(r.output for r in traces[0][1]) / len(traces[0][1])
    makers = {"round robin": ns["RoundRobin"], "least requests": ns["LeastLoaded"],
              "least tokens, oracle": Tokens, "least tokens, mean": lambda: Tokens(mean)}
    for rate, trace in traces:
        for name, make in makers.items():
            records = fleet(trace, make(), cost, workers, slots)
            print(f"  {rate:5} {name:22} p50 {1000 * p(records, 50):8.1f}  p90 {1000 * p(records, 90):8.1f}"
                  f"  p99 {1000 * p(records):8.1f} ms")


print("laptop constants, 2 workers of 4 slots, s05's trace")
table(Cost(*LAPTOP), 2, 4, [(rate, bimodal(rate)) for rate in (48, 70, 85)])
print("public constants, 16 workers of 32 slots, chat")
table(ns["GPU"], 16, 32, [(rate, poisson_trace(rate, 60, "chat", "chat", seed=1)) for rate in (130, 140)])
