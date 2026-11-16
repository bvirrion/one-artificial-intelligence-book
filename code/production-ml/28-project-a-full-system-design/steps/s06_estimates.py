"""Stage 4b: the design's estimates against what the build measures: the day's peak and
the workers it needs, recall, take rate and memory (chapter 28)."""
import numpy as np
import subshop as shop
from s01_brief import DESIGN

rng = np.random.default_rng(0)
minute = np.arange(1440)  # a generated day: a daily cycle and an evening rush
shape = 1 + 0.7 * np.sin(2 * np.pi * (minute / 60 - 14) / 24)
shape += 0.6 * np.exp(-0.5 * ((minute / 60 - 21) / 0.75) ** 2)
day_total = DESIGN["pages a day meeting an out-of-stock item"]
per_second = rng.poisson(day_total / 1440 * shape / shape.mean()) / 60
mean, peak = day_total / 86_400, per_second.max()
print(f"requests: the design's {mean:.0f}/s is the day's mean; the busiest minute "
      f"runs at {peak:.0f}/s, {peak / mean:.2f} times it")


def p99(rate, workers, service_ms, n=150_000):
    """First come first served on `workers`, lognormal service times of mean
    service_ms; the p99 of the time from arrival to answer."""
    arrive = np.cumsum(rng.exponential(1000 / rate, n))
    work = service_ms * rng.lognormal(-0.125, 0.5, n)  # mean service_ms
    free, out = np.zeros(workers), np.empty(n)
    for i, (t, s) in enumerate(zip(arrive, work, strict=True)):
        w = free.argmin()
        free[w] = max(t, free[w]) + s
        out[i] = free[w] - t
    return np.quantile(out, 0.99)


ms, target = DESIGN["service time a request, ms"], DESIGN["target utilisation"]
for name, rate in (("mean", mean), ("peak", peak)):
    workers = int(np.ceil(rate * ms / 1000 / target))
    busy = peak * ms / 1000 / workers
    print(f"workers sized from the {name}: {workers}; at the peak they are {busy:.2f} "
          f"busy, p99 {p99(peak, workers, ms):,.1f} ms against "
          f"{DESIGN['p99 budget, ms']}")

users, wanted, day = shop.events(5_000, shop.CUT, 120, seed=11)
keep = shop.KNOWN[wanted]
users, wanted, day = users[keep], wanted[keep], day[keep]
cands = shop.candidates(wanted, day)
truth = shop.best(users, wanted, day)
recall = np.mean([len(t & set(c)) / 3 for t, c in zip(truth, cands, strict=True)])
slates = shop.rank(shop.train_ranker(), users, wanted, cands)
ROWS = [("requests a second at peak", mean, peak),
        ("index, MB", DESIGN["items in the index"] * DESIGN["vector dimensions"] * 4e-6,
         shop.ITEM[shop.KNOWN].nbytes / 1e6),
        ("recall of the best substitutes at 50",
         DESIGN["recall of the best substitutes at 50"], recall),
        ("take rate today", DESIGN["take rate today"],
         shop.take_rate(users, wanted, shop.old_rule(wanted, day), day).mean()),
        ("take rate with the ranker", DESIGN["take rate expected"],
         shop.take_rate(users, wanted, slates, day).mean())]
print("quantity                               estimate  measured  measured / estimate")
for name, guess, got in ROWS:
    print(f"{name:37s} {guess:9.3f} {got:9.3f} {got / guess:20.2f}")
