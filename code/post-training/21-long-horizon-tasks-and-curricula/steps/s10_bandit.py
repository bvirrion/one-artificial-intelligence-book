from statistics import median

from lab.sft import cached

RUNS = {"top": {"schedule": "top"}, "manual": {"schedule": "manual"},
        "uniform": {"schedule": "uniform"}, "bandit": {"schedule": "bandit"}}
print("after 3000 updates  score at   2     3     4     5     6     7 digits")
print("(median of seeds 1-3; lowest and highest at 7 digits)")
for name, kw in RUNS.items():
    last = [cached("lab.curricula:run", seed=s, **kw)["rows"][-1] for s in (1, 2, 3)]
    scores = [[x["scores"][str(k)] for x in last] for k in range(2, 8)]
    mids = " ".join(f"{median(s):5.2f}" for s in scores)
    print(f"{name:13}            {mids}   ({min(scores[-1]):.2f} to {max(scores[-1]):.2f})")
out = cached("lab.curricula:run", schedule="bandit", seed=1)
print("bandit, seed 1, probabilities of 2 3 4 5 6 7 digits")
for row in out["rows"][::3]:
    print(f"{row['update']:6}  " + " ".join(f"{p:5.2f}" for p in row["probs"]))
