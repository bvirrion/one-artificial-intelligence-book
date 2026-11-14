from checklist import CHECKS
from trial import BUGS, pipeline

print(f"{'bug':<10}" + "".join(f"{name:>9}" for name in CHECKS))
caught = {}
for bug in [None, *BUGS]:
    cfg = pipeline(bug) if bug else pipeline()
    alarms = [check(cfg) for check in CHECKS.values()]
    caught[bug] = sum(alarms)
    print(f"{bug or 'honest':<10}" + "".join(f"{'X' if a else '.':>9}" for a in alarms))
print("alarms per bug:", ", ".join(f"{b or 'honest'} {n}" for b, n in caught.items()))
