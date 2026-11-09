from lab.run import _corpus
from lab.scaling import GridPoint, flops_per_token, size_of, small_pool

TARGET = GridPoint.tier("G5", 2**22)  # fixed before any fit: past the small runs in parameters and in tokens
G4 = size_of(GridPoint.tier("G4", 2**20))
rows = small_pool(G4, 2**20)  # every cached run of the recipe with at most G4's parameters and 1,048,576 tokens
train = len(_corpus("base").train)


def compute(point: dict) -> float:
    return flops_per_token(GridPoint(**{**point, "evals": ()})) * point["tokens"]


print(f"{'run':5s}{'tokens':>11s}{'seed':>5s}{'held-out':>10s}{'seconds':>9s}")
for r in rows:
    seed, scores = r["point"]["seed"], f"{r['held_out']:10.4f}{r['seconds']:9.1f}"
    print(f"{r['name']:5s}{r['tokens_seen']:11,d}{seed:5d}" + scores)
largest = max(compute(r["point"]) for r in rows)
target = flops_per_token(TARGET) * TARGET.tokens
print(f"{len(rows)} small runs, {sum(r['seconds'] for r in rows) / 60:.1f} minutes cold, "
      f"{sum(compute(r['point']) for r in rows):.3g} FLOPs in all")
print(f"target {TARGET.name} on {TARGET.tokens:,} tokens: {size_of(TARGET):,} parameters ({size_of(TARGET) / G4:.2f} "
      f"x the largest), {TARGET.tokens / 2**20:.0f} x the tokens, {target:.3g} FLOPs ({target / largest:.1f} x the "
      f"largest small run)")
print(f"passes over the {train:,} training tokens: small runs at most {2**20 / train:.2f}, "
      f"target {TARGET.tokens / train:.2f}")
