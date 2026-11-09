import numpy as np
from lab import raters as R
from lab.rm_trials import chapter_pairs

# A crowd rater costs 1 and is right 0.85 of the time on one-digit sums, 0.55 on two-digit ones
# (the hard items); an expert costs 10 and is right 0.97 of the time on both. A budget of 6000
# (three crowd labels an item) is split: a share buys expert labels, the rest an odd number of
# crowd labels for each other item, then a majority.
pairs, _ = chapter_pairs(1)
true, hard = R.truth(pairs), R.is_hard(pairs)
N, BUDGET = len(pairs), 6000


def run(share, target, seed):
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(hard) if target == "hard" else np.arange(N)
    expert = rng.permutation(pool)[: int(share * BUDGET / 10)]
    rest = np.setdiff1d(np.arange(N), expert)
    left, counts = BUDGET - 10 * len(expert), np.full(N, 0)
    # an odd number of crowd labels each, so a majority exists
    base = (left // len(rest) - 1) // 2 * 2 + 1
    counts[rest] = base
    counts[rng.choice(rest, min(len(rest), (left - base * len(rest)) // 2),
                      replace=False)] += 2
    out = np.empty(N, dtype=np.int8)
    for i in range(N):
        if i in expert:
            out[i] = true[i] if rng.random() < 0.97 else 1 - true[i]
        else:
            p = 0.55 if hard[i] else 0.85
            votes = np.where(rng.random(counts[i]) < p, true[i], 1 - true[i])
            out[i] = int(2 * votes.sum() > counts[i])
    return (out == true).mean(), (out[hard] == true[hard]).mean(), (out[~hard]
                                                                    == true[~hard]).mean()


print(f"hard items: {hard.sum()} of {N}")
print("expert share  experts on   labels right (seeds 1-3)   hard    easy")
for share in (0.0, 0.2, 0.4, 0.6, 0.7):
    for target in ("hard", "random") if share else ("hard",):
        runs = [run(share, target, s) for s in (1, 2, 3)]
        print(f"{share:12.1f}  {target if share else '-':10s}  "
              + "  ".join(f"{r[0]:.3f}" for r in runs)
              + f"    {np.median([r[1] for r in runs]):.3f}   "
                f"{np.median([r[2] for r in runs]):.3f}")
