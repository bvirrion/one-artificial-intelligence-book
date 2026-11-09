import statistics

from lab.sft import cached

CLAUSES = ("C1", "C2", "C3", "C4", "C5")


def cell(runs, cid, test="seen"):
    v = sorted(r[test][cid][1] for r in runs)
    return f"{statistics.median(v):.2f} ({v[0]:.2f}-{v[-1]:.2f})"


print("examples  " + "".join(f"{c:>17}" for c in CLAUSES))
for n in (100, 300, 1000, 2000, 3000):
    runs = [cached("lab.spec:spec_trial", seed=s, **({} if n == 2000 else {"n": n}))
            for s in (1, 2, 3)]
    print(f"{n:>8}  " + "".join(f"{cell(runs, c):>17}" for c in CLAUSES))
rare = [cached("lab.spec:spec_trial", seed=s, excited=0.05) for s in (1, 2, 3)]
print("\n2000 with '!' on 5 % of prompts instead of 20 %:")
print("          " + "".join(f"{cell(rare, c):>17}" for c in CLAUSES))
