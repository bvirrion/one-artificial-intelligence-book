from lab.evalstats import paired_diff
from signals import outcomes
from traffic import FAMILIES, week

convs = week()
right = {v: [float(r) for r, _ in outcomes(v, convs)] for v in ("A", "B")}
retry = {v: [float(a == "retry") for _, a in outcomes(v, convs)] for v in ("A", "B")}
print(f"B - A, right:   {paired_diff(right['B'], right['A']).interval.fmt()}")
print(f"B - A, retried: {paired_diff(retry['B'], retry['A']).interval.fmt()}")
print("family        B - A right  B - A retried")
for f in FAMILIES:
    idx = [i for i, c in enumerate(convs) if c.family == f]
    d_right = sum(right["B"][i] - right["A"][i] for i in idx) / len(idx)
    d_retry = sum(retry["B"][i] - retry["A"][i] for i in idx) / len(idx)
    print(f"{f:<13} {d_right:>+11.3f}  {d_retry:>+13.3f}")
own = [i for i, c in enumerate(convs) if c.own]
print(f"in the users' own wordings ({len(own)}): B - A right "
      f"{sum(right['B'][i] - right['A'][i] for i in own) / len(own):+.3f}")
