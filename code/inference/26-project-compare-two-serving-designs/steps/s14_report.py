"""The report: one page from the saved runs and the fleet's simulation, and the decision
that s01's rule gives."""
import json
import runpy

from lab.servesim import fleet

P, F = runpy.run_path("steps/s08_paired.py"), runpy.run_path("steps/s11_sim_scale.py")
D, Q, N = P["D"], P["Q"], P["N"]


def saved(step):
    return json.loads((D["SAVE"] / f"{step}.json").read_text())


def line(pairs, a, b, metric, floors):
    """b against a on one metric: the mean, its interval, the floor, and what is shown."""
    diffs = [p[b][metric] / p[a][metric] - 1 for p in pairs]
    mean, lo, hi, says = P["verdict"](diffs, floors[metric])
    return f"{mean:+.1%} [{lo:+.1%}, {hi:+.1%}], floor {floors[metric]:.1%}: {b} {says}", says


noise, pairs, sweep, mutant = map(saved, ("s07_a_vs_a", "s08_paired", "s09_load_sweep",
                                         "s13_mutant"))
floors = {m: max(abs(d[m]) for d in map(N["relative"], noise)) for m in N["METRICS"]}
print(f"QUESTION  {Q['QUESTION']}")
print(f"RUNS      {len(D['T']['TRACE'])} generated requests in {D['T']['SECONDS']:.0f} s, "
      f"{len(pairs)} alternating pairs of fresh runs; LATENCY, two engines of 8 slots")
text, good = line(pairs, "A", "B", "goodput", floors)
print(f"GOODPUT   B against A {text}")
print(f"TTFT p99  B against A {line(pairs, 'A', 'B', 'ttft99', floors)[0]}")
text, cost = line(pairs, "A", "B", "compute", floors)
print(f"COMPUTE   B against A {text}")
for rate, runs in sweep.items():
    mean, lo, hi = P["interval"]([p["B"]["goodput"] - p["A"]["goodput"] for p in runs])
    offered = len(D["T"]["make"](float(rate), 20.0)) / 20.0
    print(f"LOAD {offered:3.1f}  B - A goodput {mean:+.2f}/s [{lo:+.2f}, {hi:+.2f}]")
big = F["D"]["T"]["make"](F["PER_WORKER"] * 16, F["SECONDS"])
sim = {k: Q["goodput"](fleet(big, F["Design"](k), F["GPU"], 16, F["SLOTS"],
                             cache_blocks=F["CACHE"]), F["SECONDS"]) for k in ("A", "B")}
print(f"FLEET     16 A100s, simulated: goodput A {sim['A']:.1f}/s, B {sim['B']:.1f}/s "
      f"of {len(big) / F['SECONDS']:.1f}")
for factor, runs in mutant.items():
    text = line(runs, "B", "B'", "compute", floors)[0]
    print(f"HARNESS   steps {float(factor) - 1:.0%} longer, compute: {text}")
choice = "B" if good == "higher" and cost != "higher" else "A"
print(f"DECISION  design {choice}, by the rule written in s01 before any run")
print(f"CHANGE IT {'; '.join(Q['CHANGE'])}")
