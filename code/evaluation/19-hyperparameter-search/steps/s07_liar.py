from statistics import mean

from search import RUNGS, draws, final, halving, pool, run

settings = pool(method=False)
print("mean validation accuracy by warm-up (steps), at each rung (epochs)")
print(f"{'warm-up':>8}" + "".join(f"{e:>8}" for e in RUNGS))
for w in (0, 30, 100, 300):
    group = [c for c in settings if c["warmup"] == w]
    print(f"{w:>8}" + "".join(f"{100 * mean(run(c)['curve'][e] for c in group):>8.2f}"
                              for e in RUNGS))
lost = cut_slow = 0
for s in draws():
    best = max(s, key=final)
    first = sorted(s, key=lambda c: -run(c)["curve"][1])[:27]  # halving's first cut
    if best not in first:
        lost += 1
        cut_slow += best["warmup"] >= 100
print(f"best of 81 cut after epoch 1: {lost} of 200 searches; "
      f"warm-up of 100 steps or more: {cut_slow}")
for rung in (0, 1):
    picks = [final(halving(s, rung=rung)[0]) for s in draws()]
    print(f"halving from {RUNGS[rung]} epoch(s): {halving(draws()[0], rung=rung)[1]} epochs, "
          f"picks {100 * mean(picks):.2f} on average")
