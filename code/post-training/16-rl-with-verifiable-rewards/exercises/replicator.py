"""Weekend problem: the replicator estimate. Fit one constant c on one run, logit(share) moving by c times the gap
between the worked and direct styles' sampled scores every ten updates; then predict every other run's share path
from its own measured gaps, starting from its measured share, and compare."""
import math

from lab.sft import cached


def logit(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return math.log(s / (1 - s))


def gaps(points):
    """The worked style's sampled score minus the direct style's at each point; a style with no replies keeps the
    last gap measured."""
    out, last = [], 0.0
    for p in points:
        if p["n_direct"] and p["n_worked"]:
            last = p["right_worked"] / p["n_worked"] - p["right_direct"] / p["n_direct"]
        out.append(last)
    return out


def fit(points):
    xs = gaps(points)[:-1]
    ys = [logit(b["share"]) - logit(a["share"]) for a, b in zip(points, points[1:], strict=False)]
    keep = [(x, y) for x, y, p in zip(xs, ys, points, strict=False) if 0.02 < p["share"] < 0.98]
    return sum(x * y for x, y in keep) / sum(x * x for x, _ in keep)


def predict(points, c):
    s, out = points[0]["share"], [points[0]["share"]]
    for g in gaps(points)[:-1]:
        s = 1 / (1 + math.exp(-(logit(s) + c * g)))
        out.append(s)
    return out


def run(fn, **kw):
    return cached(f"lab.reasoning:{fn}", **kw)["points"]


c = fit(run("rlvr_trial", digits=3, sft=1500, seed=1))
print(f"fitted on 3 digits, seed 1: c = {c:.2f} per ten updates")
cases = [("3 digits", "rlvr_trial", {"digits": 3, "sft": 1500}), ("2 digits", "rlvr_trial", {"digits": 2, "sft": 1500}),
         ("4 digits", "rlvr_trial", {"digits": 4, "sft": 2000}),
         ("2 digits, sloppy", "rlvr_trial", {"digits": 2, "sft": 1500, "start": "sloppy"}),
         ("3 digits, 3000 SFT", "rlvr_trial", {"digits": 3, "sft": 3000}),
         ("units digit task", "variant_trial", {"task": "units"})]
for name, fn, kw in cases:
    for s in (1, 2, 3):
        points = run(fn, seed=s, **kw)
        guess = predict(points, c)
        err = max(abs(g - p["share"]) for g, p in zip(guess, points, strict=True))
        print(f"{name:>18}, seed {s}: share at 0 {points[0]['share']:.2f}; at 50 predicted {guess[5]:.2f},"
              f" measured {points[5]['share']:.2f}; at 200 predicted {guess[20]:.2f}, measured"
              f" {points[20]['share']:.2f}; largest error {err:.2f}")
