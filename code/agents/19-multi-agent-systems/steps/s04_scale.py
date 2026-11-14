from lead import Lead, trial
from team import make_web, questions, summary

web = make_web()
batch = questions(web, 100)
print("questions on four companies, subagents in threads")
for n in (1, 2, 3, 4, 6, 8):
    print(f"  n={n}: {summary(trial(web, batch, Lead(n=n), parallel=True))}")
single = questions(web, 100, size=1, seed=1)
print("questions on one company")
for n in (1, 2, 4):
    total = trial(web, single, Lead(n=n), parallel=True)
    print(f"  n={n}: {summary(total, size=1)}")
