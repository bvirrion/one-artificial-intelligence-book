"""The model's report: the acceptance table on the held-out points, the summary, the point it
misses most and the ablation that explains it, and what it cannot predict."""
from statistics import median

from acceptance import TOLERANCE, accept, fit
from points import dev, test
from throughput import error

f, o = fit(dev)
print(f"model: f = {f:.2f}, o = {o:.1f}, fitted on {len(dev)} points; judged on {len(test)}")
for x in test:
    e = error(x, f, o)
    verdict = ("pass" if abs(e) <= TOLERANCE else "FAIL") if x.paper == "F1" else "reported"
    print(f"  {x.name:21} {x.paper} {e:+6.1%}  {verdict}")
errors = {x.name: error(x, f, o) for x in test}
worst = max(errors, key=lambda k: abs(errors[k]))
x = next(x for x in test if x.name == worst)
print(f"median {median(map(abs, errors.values())):.1%}; worst {worst}, {errors[worst]:+.1%}")
print(f"  with the published interleaved schedule at V = 4 (V not published): "
      f"{error(x, f, o, v=4):+.1%}")
print(accept(dev, test, f, o))
print("cannot predict: the software stack (MT-NLG vs Narayanan's 530B, same layout),")
print("  the share of peak of small matrix products, an unpublished schedule's V")
