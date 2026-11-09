import csv
import statistics

from lab.corpus import DATA

rows = list(csv.DictReader(open(DATA / "published_configs.csv", encoding="utf8")))
head_d = sorted(int(r["head_d"]) for r in rows if r["head_d"])
print(f"head width d_h: {len(head_d)} models, from {head_d[0]} to {head_d[-1]}, "
      f"median {statistics.median(head_d):.0f}; values {sorted(set(head_d))}")
ratios = sorted({(r["family"], round(int(r["d_ff"]) / int(r["d"]), 2)) for r in rows if r["d_ff"]})
print("feed-forward ratio d_ff / d by family:", ", ".join(f"{f} {x}" for f, x in ratios))
aspect = sorted((int(r["d"]) / int(r["layers"]), r["model"]) for r in rows)
print(f"aspect d / N: from {aspect[0][0]:.0f} ({aspect[0][1]}) to {aspect[-1][0]:.0f} ({aspect[-1][1]}), "
      f"median {statistics.median(a for a, _ in aspect):.0f}")
mismatch = [r["model"] for r in rows if r["head_d"] and int(r["heads"]) * int(r["head_d"]) != int(r["d"])]
print(f"heads x head width differs from d in {len(mismatch)}: {', '.join(mismatch)}")
reported = [float(r["params_reported"][:-1]) * {"M": 1e6, "B": 1e9}[r["params_reported"][-1]] for r in rows]
share = sorted((12 * int(r["layers"]) * int(r["d"]) ** 2 / p, r["model"]) for r, p in zip(rows, reported, strict=True))
print(f"12 N d^2 over the reported count: from {share[0][0]:.2f} ({share[0][1]}) to {share[-1][0]:.2f} "
      f"({share[-1][1]}), median {statistics.median(s for s, _ in share):.2f}")
