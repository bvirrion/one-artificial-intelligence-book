import csv
import math

from lab.corpus import DATA

rows = list(csv.DictReader(open(DATA / "published_configs.csv", encoding="utf8")))
x = [math.log(int(r["layers"])) for r in rows]
y = [math.log(int(r["d"])) for r in rows]
mx, my = sum(x) / len(x), sum(y) / len(y)
slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sum((a - mx) ** 2 for a in x)
intercept = my - slope * mx
residual = [b - (intercept + slope * a) for a, b in zip(x, y, strict=True)]
r2 = 1 - sum(e * e for e in residual) / sum((b - my) ** 2 for b in y)
print(f"log d = {intercept:.2f} + {slope:.2f} log N over {len(rows)} models; R^2 {r2:.2f}")
print(f"so d is about {math.exp(intercept):.0f} N^{slope:.2f}: N = 12 gives {math.exp(intercept) * 12**slope:.0f}, "
      f"N = 96 gives {math.exp(intercept) * 96**slope:.0f}")
worst = sorted(zip(residual, (r["model"] for r in rows), strict=True))
print(f"narrowest for its depth: {worst[0][1]} ({math.exp(worst[0][0]):.2f}x); "
      f"widest: {worst[-1][1]} ({math.exp(worst[-1][0]):.2f}x)")
