import statistics

from lab.sft import cached

runs = [cached("lab.conversations:conversation_trial", data="single", seed=seed)
        for seed in (1, 2, 3)]


def row(name, key, part):
    values = [statistics.median(r[key][part][t] for r in runs) for t in range(5)]
    print(f"{name:<22}" + "".join(f"{v:6.2f}" for v in values))


print("median of 3 seeds     turn 1     2     3     4     5")
row("rule followed", "system", "comply")
row("answer right", "system", "correct")
row("rule unstated: follows", "unstated", "comply")
row("rule unstated: right", "unstated", "correct")
