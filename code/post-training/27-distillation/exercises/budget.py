"""Weekend problem: the query curve. Suite score against the number of distillation prompts (teacher queries), with
all six families and with add left out, mean of three seeds; a fit s(n) = a - b n^(-c) to each; the score each
fit predicts at 10,000 queries, the queries it needs for a target, and with add left out the same from the five
families shown plus add's floor: the prompt-coverage term."""
from lab.sft import cached

NS = (100, 300, 1000, 3000)


def mean(xs):
    return sum(xs) / len(xs)


def curve(**kw):
    rows = []
    for n in NS:
        runs = [cached("lab.distill:behaviour_trial", seed=s, **kw, **({"n": n} if n != 3000 else {}))["student"]
                for s in (1, 2, 3)]
        others = [mean([v for f, v in r["by_family"].items() if f != "add"]) for r in runs]
        rows.append((n, mean([r["score"] for r in runs]), mean([r["by_family"]["add"] for r in runs]), mean(others)))
    return rows


def fit(points):
    best = None
    for k in range(5, 301):
        c = k / 100
        xs = [n ** -c for n, _ in points]
        mx, my = mean(xs), mean([y for _, y in points])
        b = -sum((x - mx) * (y - my) for x, (_, y) in zip(xs, points, strict=True)) / sum((x - mx) ** 2 for x in xs)
        a = my + b * mx
        err = sum((a - b * x - y) ** 2 for x, (_, y) in zip(xs, points, strict=True))
        if best is None or err < best[0]:
            best = (err, a, b, c)
    return best[1:]


for label, kw in (("all six families", {}), ("add left out", {"held_out": "add"})):
    rows = curve(**kw)
    print(label)
    for n, score, add, others in rows:
        print(f"  {n:>5} queries: suite {score:.3f}, add {add:.3f}, the five others {others:.3f}")
    a, b, c = fit([(n, score) for n, score, _, _ in rows])
    print(f"  fit s(n) = {a:.3f} - {b:.2f} n^-{c:.2f}; s(10000) = {a - b * 10000 ** -c:.3f}")
    for target in (0.40, 0.45, 0.50):
        need = (b / (a - target)) ** (1 / c) if target < a else float("inf")
        print(f"  target {target:.2f}: {need:,.0f} queries" if need < float("inf") else f"  target {target:.2f}: "
              f"above the fit's ceiling {a:.3f}")
    if kw:  # the coverage term: the five families shown follow their own curve, add stays at its floor
        ao, bo, co = fit([(n, others) for n, _, _, others in rows])
        floor = rows[-1][2]
        print(f"  the five others: fit {ao:.3f} - {bo:.2f} n^-{co:.2f}; add's floor {floor:.3f}; "
              f"ceiling of the suite (5 x {ao:.3f} + {floor:.3f}) / 6 = {(5 * ao + floor) / 6:.3f}")
        for target in (0.40, 0.45):
            o = (6 * target - floor) / 5
            need = (bo / (ao - o)) ** (1 / co) if o < ao else float("inf")
            print(f"  target {target:.2f} needs the others at {o:.3f}: "
                  + (f"{need:,.0f} queries" if need < float("inf") else "never"))
