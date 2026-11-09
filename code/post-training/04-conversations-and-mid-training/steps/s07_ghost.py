import statistics

from lab.sft import cached

RUNS = [("rule in one-turn data", "single"), ("ghost attention", "ghost")]
print("median of 3 seeds                     turn 1     2     3     4     5")
for name, data in RUNS:
    runs = [cached("lab.conversations:conversation_trial", data=data, seed=seed)
            for seed in (1, 2, 3)]
    for part, label in (("comply", "rule followed"), ("correct", "answer right")):
        values = [statistics.median(r["system"][part][t] for r in runs) for t in range(5)]
        print(f"{name + ': ' + label:<38}" + "".join(f"{v:6.2f}" for v in values))
    low = [min(r["system"]["comply"][t] for r in runs) for t in range(5)]
    print(f"{'  rule followed, lowest seed':<38}" + "".join(f"{v:6.2f}" for v in low))
