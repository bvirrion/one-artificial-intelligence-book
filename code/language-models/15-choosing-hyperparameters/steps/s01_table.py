import csv

from lab.corpus import DATA

rows = list(csv.DictReader(open(DATA / "published_configs.csv", encoding="utf8")))
print(f"{len(rows)} models from {len({r['family'] for r in rows})} families, {min(r['year'] for r in rows)} to "
      f"{max(r['year'] for r in rows)}")
print("model                  layers       d  heads  head_d     d_ff   vocab  context")
for r in rows[::5]:
    print(f"{r['model']:22s} {r['layers']:>6s} {r['d']:>7s} {r['heads'] or '-':>6s} {r['head_d'] or '-':>7s} "
          f"{r['d_ff'] or '-':>8s} {r['vocab'] or '-':>7s} {r['context'] or '-':>8s}")
print("missing:", {k: sum(not r[k] for r in rows) for k in ("heads", "head_d", "d_ff", "vocab", "context")})
