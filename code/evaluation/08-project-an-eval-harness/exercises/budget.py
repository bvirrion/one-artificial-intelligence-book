"""Weekend problem: the harness's error budget. For each suite: the paired spread of small - B,
the design effect of its clusters and the smallest difference it can call; B's spread over
three prompt formats; B's spread over five sampling seeds; the judge against the program."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from statistics import pstdev, stdev  # noqa: E402

import evalkit as kit  # noqa: E402
from lab import harness as h  # noqa: E402
from lab.evalstats import mde, mean_ci  # noqa: E402

results = kit.evaluate()
print("suite       items  sd(small-B)  design effect  smallest difference called (80 %)")
for s in kit.SUITES:
    a, b = results["B", s].per_item(), results["small", s].per_item()
    sd = stdev(b[k] - a[k] for k in a)
    naive, clustered = mean_ci(list(a.values())), results["B", s].score()["all"]
    deff = (clustered.width / naive.width) ** 2
    n = len(a)
    print(f"{s:<11} {n:>5}  {sd:11.3f}  {deff:13.1f}  {mde(sd, n, alpha=0.0125):.3f} independent,"
          f" {mde(sd, n / deff, alpha=0.0125):.3f} clustered")
formats = {"chat": h.CHAT, "system": h.with_system("You are a helpful assistant."),
           "one-shot": h.few_shot([("Repeat: nine", "nine")])}
for s in ("tasks", "wordings"):
    got = [kit.run(kit.load(s).replace(format=f), kit.adapter("B", s)).score()["all"].estimate
           for f in formats.values()]
    print(f"B on {s:<9} by format " + " ".join(f"{x:.3f}" for x in got) + f"  spread {max(got) - min(got):.3f}")
hot = kit.load("tasks").replace(decoding=h.Decoding(max_new=12, temperature=0.7))
by_seed = [h.run(hot, kit.adapter("B", "tasks"), seeds=(s,)).score()["all"].estimate for s in range(5)]
print("B on tasks at t=0.7 by seed " + " ".join(f"{x:.3f}" for x in by_seed) + f"  sd {pstdev(by_seed):.3f}")
judged = [results[v, "free-form"].score()["all"].estimate for v in kit.VERSIONS]
print("free-form, judge " + " ".join(f"{x:.3f}" for x in judged) + "  rubric program 0.000 for all")
