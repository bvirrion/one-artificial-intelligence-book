import statistics

from grokking import FRACTIONS, first, run

print("fraction  fit at (median)  held-out 0.99 at (each seed)    median")
for f in FRACTIONS:
    logs = [run(fraction=f, seed=s) for s in range(5 if f == 0.3 else 3)]
    fit = statistics.median(first(log, "train") for log in logs)
    gen = [first(log, "test") for log in logs]
    mid = statistics.median(gen) if None not in gen else "never"
    print(f"{f:>8}  {fit:>15}  {str([g or 'never' for g in gen]):<30} {mid:>6}")
