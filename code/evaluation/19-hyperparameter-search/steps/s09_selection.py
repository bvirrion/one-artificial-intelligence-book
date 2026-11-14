from statistics import mean

from search import final, pool, run

print(f"{'':<21}{'validation':>11}{'test':>8}{'test - validation':>19}")
for name, method in (("baseline", False), ("method", True)):
    ranked = sorted(pool(method), key=final, reverse=True)  # best on validation first
    for label, group in (("best", ranked[:1]), ("top ten", ranked[:10]),
                         ("middle ten", ranked[95:105]), ("all 200", ranked)):
        v = mean(final(c) for c in group)
        t = mean(run(c)["test"] for c in group)
        print(f"{name + ', ' + label:<21}{100 * v:>11.2f}{100 * t:>8.2f}"
              f"{100 * (t - v):>+19.2f}")
