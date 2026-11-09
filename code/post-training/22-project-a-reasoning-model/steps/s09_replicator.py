import math

from lab.sft import cached


def logit(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return math.log(s / (1 - s))


def gaps(points):
    """The worked style's sampled score minus the direct style's, at each point."""
    out, last = [], 0.0
    for p in points:
        if p["n_direct"] and p["n_worked"]:
            last = p["right_worked"] / p["n_worked"] - p["right_direct"] / p["n_direct"]
        out.append(last)
    return out


def fit(points):
    """One constant c: logit(share) moves by c times the gap every ten updates."""
    xs = gaps(points)[:-1]
    ys = [logit(b["share"]) - logit(a["share"])
          for a, b in zip(points, points[1:], strict=False)]
    return sum(x * y for x, y in zip(xs, ys, strict=True)) / sum(x * x for x in xs)


def predict(points, c):
    s, out = points[0]["share"], [points[0]["share"]]
    for g in gaps(points)[:-1]:
        s = 1 / (1 + math.exp(-(logit(s) + c * g)))
        out.append(s)
    return out


runs = {(d, s): cached("lab.reasoner:project", **kw, seed=s)["points"]
        for d, kw in ((2, {}), (3, {"digits": 3, "sft": 2000, "updates": 200}))
        for s in (1, 2, 3)}
c = fit(runs[2, 1])
print(f"fitted on 2 digits, seed 1: c = {c:.2f} per ten updates")
for (digits, seed), points in runs.items():
    guess = predict(points, c)
    err = max(abs(g - p["share"]) for g, p in zip(guess, points, strict=True))
    print(f"{digits} digits, seed {seed}: share {points[0]['share']:.2f} at 0; at the end"
          f" predicted {guess[-1]:.2f}, measured {points[-1]['share']:.2f};"
          f" largest error {err:.2f}")
