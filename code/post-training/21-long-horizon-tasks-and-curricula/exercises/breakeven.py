"""The curriculum break-even. Direct training at k digits costs d_k = d2 * r**(k - 2)
updates to reach the threshold; a curriculum pays d2 for its first stage and (1 - f) d_k for
each later one, f being the share of a stage's cost that the stages before it save. The
curriculum to K digits is cheaper than direct training at K when f exceeds the break-even
transfer f* = 1 - (d_K - d2) / (d_3 + ... + d_K). Then the costs measured in this chapter's
runs."""
from lab.sft import cached


def break_even(r: float, top: int, d2: float = 300.0) -> float:
    d = {k: d2 * r ** (k - 2) for k in range(2, top + 1)}
    return 1 - (d[top] - d2) / sum(d[k] for k in range(3, top + 1))


print("growth r   break-even transfer f* at K =    4      7     10")
for r in (1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
    print(f"{r:8.2f} {' ':31}" + " ".join(f"{break_even(r, k):6.2f}" for k in (4, 7, 10)))
print("measured: updates until the score at 7 digits first reaches 0.8 (checks every 250)")
for seed in (1, 2, 3):
    rows = cached("lab.curricula:run", schedule="top", seed=seed)["rows"]
    first = next((r["update"] for r in rows if r["scores"]["7"] >= 0.8), None)
    drawn = cached("lab.curricula:run", schedule="manual", seed=seed)["drawn"]
    stages = " ".join(f"{drawn[str(k)]:5}" for k in range(2, 8))
    print(f"seed {seed}: direct {first}; curriculum's batches at 2-7 digits {stages}")
