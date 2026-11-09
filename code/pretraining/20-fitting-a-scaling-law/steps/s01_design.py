from lab.scaling import GridPoint, flops_per_token, pool, size_of

TARGET = GridPoint.tier("G5", 2**22)  # the run ch. 26 makes; until then, the point every law here must predict
rows = pool()  # every run so far past 262,144 tokens, one per size and length, seed 1: all from the cache
print(f"{'model':9s}{'parameters':>11s}{'tokens':>12s}"
      f"{'tokens/param':>14s}{'FLOPs':>10s}{'held-out':>10s}")
for r in rows:
    point = GridPoint(**{**r["point"], "evals": ()})
    print(f"{r['name']:9s}{r['parameters']:11,}{r['tokens_seen']:12,}{r['tokens_seen'] / r['parameters']:14.1f}"
          f"{flops_per_token(point) * r['tokens_seen']:10.2e}{r['held_out']:10.4f}")
print(f"{len(rows)} runs, {len({r['name'] for r in rows})} sizes, "
      f"{sum(flops_per_token(GridPoint(**{**r['point'], 'evals': ()})) * r['tokens_seen'] for r in rows):.2e} FLOPs")
P = size_of(TARGET)
print(f"target: G5 on {TARGET.tokens:,} tokens, {P:,} parameters, {TARGET.tokens / P:.1f} tokens a parameter, "
      f"{flops_per_token(TARGET) * TARGET.tokens:.2e} FLOPs; the most tokens G5 has seen: "
      f"{max(r['tokens_seen'] for r in rows if r['name'] == 'G5'):,}")
