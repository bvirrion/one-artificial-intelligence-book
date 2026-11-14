"""Exercise 7: in-context learning on our base model, family by family: the mean log-probability
of the right answer with 0 and with 3 worked examples."""
from common import step

s = step("s07_icl.py")
families = sorted({t.family for t in s["tasks"]})
for fam in families:
    tasks = [t for t in s["tasks"] if t.family == fam]
    a = [sum(s["score"](t, k)[0] for t in tasks) / len(tasks) for k in (0, 3)]
    print(f"{fam:13} {len(tasks):3} tasks: {a[0]:7.3f} with none, {a[1]:7.3f} with three, change {a[1] - a[0]:+.3f}")
