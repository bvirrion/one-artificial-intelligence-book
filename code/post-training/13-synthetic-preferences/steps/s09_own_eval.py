from statistics import median

from lab.sft import cached

# An evaluation set written by the same pipeline: 300 of the tasks each generation trained on,
# graded against the answers written with them and by the checker, next to the real suite.
runs = [cached("lab.sft:synthetic_trial", seed=s)["generations"] for s in (1, 2, 3)]
print("gen  own tasks, own answers  own tasks, checker  real suite   (medians, seeds 1-3)")
for g in range(6):
    keys = ("own_written", "own_gold", "score")
    own, gold, suite = (median(r[g][k] for r in runs) for k in keys)
    print(f"{g:3d}  {own:22.2f}  {gold:18.2f}  {suite:10.2f}")
