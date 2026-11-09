"""The weekend problem: from the saved runs and the simulation to a named result."""
import csv
import json

from common import step
from lab.servesim import fleet

P, F = step("s08_paired"), step("s11_sim_scale")
ROWS = csv.DictReader(open("../../../data/inference/gpus_2026-11.csv", encoding="utf8"))
A100 = float(next(r for r in ROWS if r["name"] == "A100 80GB SXM")["price_gpu_hour"])
D, N = P["D"], P["N"]
saved = {s: json.loads((D["SAVE"] / f"{s}.json").read_text())
         for s in ("s07_a_vs_a", "s08_paired", "s09_load_sweep")}
floor = max(abs(d["goodput"]) for d in map(N["relative"], saved["s07_a_vs_a"]))
pairs = saved["s08_paired"]
mean, lo, hi, says = P["verdict"]([p["B"]["goodput"] - p["A"]["goodput"] for p in pairs], 0.0)
a = sum(p["A"]["goodput"] for p in pairs) / len(pairs)
print(f"Part I: B - A goodput {mean:+.2f}/s [{lo:+.2f}, {hi:+.2f}] on A's {a:.2f}/s; "
      f"A against A up to {floor:.1%}")
for rate, runs in saved["s09_load_sweep"].items():
    m, lo, hi = P["interval"]([p["B"]["goodput"] - p["A"]["goodput"] for p in runs])
    print(f"Part II: chat_trace rate {float(rate):3.0f}: B - A {m:+.2f}/s [{lo:+.2f}, {hi:+.2f}]")
for per in (4.0, 8.2, 16.0):
    trace = F["D"]["T"]["make"](per * 16, F["SECONDS"])
    good = {}
    for kind in ("A", "B"):
        records = fleet(trace, F["Design"](kind), F["GPU"], 16, F["SLOTS"], cache_blocks=F["CACHE"])
        good[kind] = sum(len(r.times) for r in records if D["Q"]["good"](r))
    cost = {k: 16 * A100 / (3600 * g / F["SECONDS"]) * 1e6 for k, g in good.items()}
    print(f"Part III: 16 A100s, chat_trace rate {per:4.1f} a worker: A ${cost['A']:.2f}, "
          f"B ${cost['B']:.2f} a million good tokens, B saves {1 - cost['B'] / cost['A']:.0%}")
