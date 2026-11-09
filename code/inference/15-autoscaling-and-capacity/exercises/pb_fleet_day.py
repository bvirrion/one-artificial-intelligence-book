"""Weekend problem: a fleet for one generated weekday, from a worker's capacity to the plan in worker-hours, the cost
of a 30 % surprise, and a check of the minute model against the fleet simulator at the day's peak."""
import numpy as np
from _sim import minutes
from lab.servesim import Continuous, Cost, fleet, latency_report, simulate
from lab.trace import poisson_trace, varying_trace

ns = minutes()
DAY, SLOW = ns["DAY"], ns["SLOW"]
GPU = Cost(13.4e9 / 2039e9, 13.4e9 / 312e12, 524_288 / 2039e9, 13.4e9 / 156e12)  # as in s03

print("== Part I: what one worker takes inside a p99 TTFT of 0.45 s, 32 slots")
for rate in np.arange(5.0, 8.01, 0.25):
    report = latency_report(simulate(poisson_trace(rate, 600, "chat", "chat", seed=1), Continuous(), GPU, 32))
    print(f"  {rate:5.2f}/s  p99 {report['ttft'][99]:.3f} s  slots used {report['busy_slots'] / 32:.0%}")

rate = ns["fresh"][0]
day = slice(8 * DAY, 9 * DAY)  # a Tuesday of the second week
need = rate[day] / ns["CAPACITY"]
print("== Part II: the day")
print(f"  mean {rate[day].mean():.1f} requests a second, peak minute {rate[day].max():.1f};"
      f" workers needed: mean {need.mean():.1f}, peak {need.max():.1f}")


def above(workers):
    return np.maximum(0.0, rate[day] - workers * ns["CAPACITY"]).sum() / rate[day].sum()


fixed = int(np.ceil(need.max()))
print(f"  a fixed fleet of {fixed} for the peak minute: {24 * fixed} worker-hours, above {above(fixed):.2%}")
print("== Part III: scaled fleets for the day (worker-hours, share above capacity)")
for name, wanted, lag in (("reactive, lag 5", ns["reactive"](rate, 0.1), 5),
                          ("reactive, lag 30", ns["reactive"](rate, 0.8), 30),
                          ("seasonal, lag 30, s13's plan", ns["seasonal"](rate, 0.8, SLOW), SLOW)):
    w = ns["serving"](wanted, lag)[day]
    print(f"  {name:30} {w.sum() / 60:6.0f} h  above {above(w):.2%}")
plan = ns["serving"](ns["seasonal"](rate, 0.8, SLOW), SLOW)
print("== Part IV: 30 % more demand than the forecast knew")
surprised = rate * 1.3
w = ns["serving"](ns["seasonal"](surprised, 0.8, SLOW), SLOW)[day]
over = np.maximum(0.0, surprised[day] - w * ns["CAPACITY"]).sum() / surprised[day].sum()
fixed_over = np.maximum(0.0, surprised[day] - fixed * ns["CAPACITY"]).sum() / surprised[day].sum()
print(f"  plan: {w.sum() / 60:.0f} h, above {over:.2%};  fixed {fixed}: {24 * fixed} h, above {fixed_over:.2%}")

print("== Part V: the minute model against the fleet simulator, 20 minutes around the peak")
peak = int(np.argmax(rate[day])) + 8 * DAY
start = max(8 * DAY, peak - 10)
minute_rate = rate[start:start + 20]
trace = varying_trace(lambda t: minute_rate[min(19, int(t // 60))], 1200, "chat", "chat", seed=5)
fleets = {"the plan": plan[start:start + 20],
          "reactive, lag 5, 10 %": ns["serving"](ns["reactive"](rate, 0.1), 5)[start:start + 20],
          **{f"need rounded down - {k}": np.floor(rate[start:start + 20] / ns["CAPACITY"]) - k
             for k in range(4)}}
print(f"  {len(trace):,} requests")
for name, minute_workers in fleets.items():

    class Planned:
        """Least loaded among the workers the fleet has serving this minute."""

        def route(self, req, pool, now, workers=minute_workers):
            n = int(workers[min(19, int(now // 60))])
            return min(range(n), key=lambda k: pool[k].load)

    records = fleet(trace, Planned(), GPU, int(minute_workers.max()), 32)
    ttft = np.array([r.first - r.arrival for r in records])
    model = np.maximum(0.0, minute_rate - minute_workers * ns["CAPACITY"]).sum() / minute_rate.sum()
    print(f"  {name:23} {minute_workers.min():.0f}-{minute_workers.max():.0f} workers;"
          f" model above {model:6.2%}; late {np.mean(ttft > 0.45):6.2%}, p99 {np.percentile(ttft, 99):.3f} s")
