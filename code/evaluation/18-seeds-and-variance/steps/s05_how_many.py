from statistics import stdev

from digits import CONTROL, RECIPE, acc, right_ranking, runs, same

new = [acc(b) for b in runs(RECIPE, same(100))]
old = [acc(b) for b in runs(CONTROL, same(100))]
paired = sum(a > b for a, b in zip(new, old, strict=True))
wrong = sum(a < b for a, b in zip(new, old, strict=True))
print(f"one seed each, same seed: warm-up ahead {paired}, behind {wrong}, tied "
      f"{100 - paired - wrong} of 100")
ahead = sum(a > b for a in new for b in old)
behind = sum(a < b for a in new for b in old)
print(f"one seed each, any seeds: ahead {ahead / 100:.0f}%, behind {behind / 100:.0f}%")

sd = stdev(new)
print(f"right ranking, the 100 runs against themselves shifted by k sd "
      f"({100 * sd:.2f} points)")
print(" runs  " + "  ".join(f"k={k}" for k in (1, 2, 3)))
for n in (1, 2, 3, 5, 10):
    print(f"{n:>5}  " + "  ".join(f"{right_ranking(new, n, k * sd):.2f}" for k in (1, 2, 3)))
