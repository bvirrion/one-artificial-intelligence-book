from statistics import mean

from search import final, pool, run

top = sorted(pool(method=False), key=final, reverse=True)[:5]  # the search's top five, seed 0
print(f"{'rank':>4}{'seed 0':>8}{'seeds 1-5':>11}  setting")
again = {}
for i, c in enumerate(top, 1):
    again[i] = mean(run(c, s)["curve"][27] for s in range(1, 6))
    print(f"{i:>4}{100 * final(c):>8.2f}{100 * again[i]:>11.2f}  lr {c['lr']}, hidden "
          f"{c['hidden']}, batch {c['batch']}, warm-up {c['warmup']}")
print(f"top five: seed 0 {100 * mean(map(final, top)):.2f}, new seeds "
      f"{100 * mean(again.values()):.2f}; best on new seeds: rank "
      f"{max(again, key=again.get)}")
