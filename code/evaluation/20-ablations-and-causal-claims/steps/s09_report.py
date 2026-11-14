import itertools
from statistics import mean

from ablate import BARE, PARTS, RECIPE, recipe, runs, tuned
from lab.evalstats import paired_diff

full, bare = runs(RECIPE), runs(BARE)
best = runs(tuned(RECIPE))
score = {b: mean(runs({**BARE, **dict(zip(PARTS, b, strict=True))}))
         for b in itertools.product((0, 1), repeat=4)}
added = {p: [] for p in PARTS}
for order in itertools.permutations(range(4)):
    on = [0, 0, 0, 0]
    for i in order:
        before, on[i] = score[tuple(on)], 1
        added[PARTS[i]].append(score[tuple(on)] - before)


def cell(iv):
    return f"{iv.estimate:+.2f} [{iv.low:+.2f}, {iv.high:+.2f}]"


print(f"{'part':<8}{'alone':>21}{'last':>21}{'last, re-tuned':>21}{'order range':>16}")
for p in PARTS:
    alone = paired_diff(runs({**BARE, p: 1}), bare).interval
    last = paired_diff(full, runs(recipe(**{p: 0}))).interval
    again = tuned(recipe(**{p: 0}, epochs=80 if p == "augment" else 40))
    fair = paired_diff(best, runs(again)).interval
    span = f"{min(added[p]):+.2f} to {max(added[p]):+.2f}"
    print(f"{p:<8}{cell(alone):>21}{cell(last):>21}{cell(fair):>21}{span:>16}")
pairs = []
for a, b in itertools.combinations(range(4), 2):  # two-way effects of the factorial
    plus = [v for k, v in score.items() if k[a] == k[b]]  # both on or both off
    minus = [v for k, v in score.items() if k[a] != k[b]]
    pairs.append(f"{PARTS[a]} x {PARTS[b]} {mean(plus) - mean(minus):+.2f}")
print("interactions:", ", ".join(pairs[:3]))
print("             ", ", ".join(pairs[3:]))
print("seeds 0-9 paired; re-tuned: 5 learning rates on seeds 100-102 per row; without")
print("shifts at 80 epochs (equal steps); validation set of 300 images, test set unread")
