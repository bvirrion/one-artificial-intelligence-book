from statistics import mean

from recipe import NEW, runs

BASE = {**NEW, "warmup": 0}
KNOBS = {"warm-up 100": {"warmup": 100}, "hidden 32": {"hidden": 32}, "lr 1e-3": {"lr": 1e-3},
         "decay 0.05": {"decay": 0.05}, "batch 64": {"batch": 64}}


def effect(change, epochs):
    """Mean paired gain of one change over the base recipe, 10 seeds, at a training length."""
    base = {**BASE, "epochs": epochs}
    a, b = runs({**base, **change}, range(10)), runs(base, range(10))
    return mean(x - y for x, y in zip(a, b, strict=True))


cheap = {k: effect(v, 10) for k, v in KNOBS.items()}
full = {k: effect(v, 40) for k, v in KNOBS.items()}
print(f"{'change':<13}{'10 epochs':>10}{'40 epochs':>11}  same sign")
for k in KNOBS:
    print(f"{k:<13}{100 * cheap[k]:>+10.2f}{100 * full[k]:>+11.2f}  {cheap[k] * full[k] > 0}")
order = lambda d: sorted(d, key=d.get, reverse=True)  # noqa: E731
print("ranked by the cheap run:", ", ".join(order(cheap)))
print("ranked by the full run: ", ", ".join(order(full)))
