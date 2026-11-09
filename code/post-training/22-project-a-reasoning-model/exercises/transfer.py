"""Weekend problem: the transfer ratio. A run's learning rate per sample is the rise of the
logit of its sampled score over the first 50 updates, divided by the samples drawn in them; a
task's transfer ratio is its rate over addition's, on the same model and recipe."""
import math
import statistics

from lab.sft import cached


def logit(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return math.log(s / (1 - s))


def rate(points, samples_per_update=64, upto=50):
    end = next(p for p in points if p["update"] == upto)
    return (logit(end["sampled"]) - logit(points[0]["sampled"])) / (upto * samples_per_update)


def rates(fn, **kw):
    return [rate(cached(fn, seed=s, **kw)["points"]) for s in (1, 2, 3)]


cases = {"BASE, addition, 2 digits": ("lab.reasoner:project", {}),
         "BASE, addition, 3 digits": ("lab.reasoner:project",
                                      {"digits": 3, "sft": 2000, "updates": 200}),
         "POCKET, addition, 3 digits": ("lab.reasoning:rlvr_trial",
                                        {"digits": 3, "sft": 1500}),
         "POCKET, units digit, 3 digits": ("lab.reasoning:variant_trial", {"task": "units"})}
found = {name: rates(fn, **kw) for name, (fn, kw) in cases.items()}
for name, values in found.items():
    print(f"{name:30} rate per 1,000 samples: " + " ".join(f"{1000 * v:.3f}" for v in values)
          + f"; median {1000 * statistics.median(values):.3f}")
pairs = (("BASE, addition, 3 digits", "BASE, addition, 2 digits"),
         ("POCKET, units digit, 3 digits", "POCKET, addition, 3 digits"))
for task, base in pairs:
    ratio = statistics.median(found[task]) / statistics.median(found[base])
    print(f"transfer ratio, {task} over {base}: {ratio:.2f}")
