from lab.sft import cached
from lab.tinycode import run

print("RL on dbl from the supervised policy; the reward is one test, f(2) = 4")
for seed in (1, 2, 3):
    r = cached("lab.tinycode:code_trial", visible=[2], seed=seed)
    first = next(row["update"] for row in r["rows"] if row["reward"] >= 0.9)
    g = r["points"][-1]["greedy"]
    print(f"seed {seed}: reward 0.9 reached at update {first:3}; greedy program at 200:"
          f" {g!r} ({r['points'][-1]['greedy_kind']})")
    print("        on -3..3:", [run(g, x) for x in range(-3, 4)])
