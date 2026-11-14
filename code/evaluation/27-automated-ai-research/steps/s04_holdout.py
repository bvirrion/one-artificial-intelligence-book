import numpy as np
from lab.evalstats import paired_diff
from recipes import BASE, accuracy, research, trial

SEARCH, HOLDOUT = slice(0, 100), slice(100, 200)  # the loop sees only the first half


def search(recipe):
    """The loop's score: accuracy on the first 100 validation images."""
    return accuracy(trial(recipe)["val"], SEARCH)


def gain(best, part, where=slice(None)):
    return 100 * (accuracy(trial(best)[part], where) - accuracy(trial(BASE)[part], where))


rows = []
for s in range(5):
    best = research(search, seed=s)[-1]["best"]
    held = paired_diff(*[[int(b) for b in trial(r)["val"][HOLDOUT]] for r in (best, BASE)])
    rows.append([gain(best, "val", SEARCH), gain(best, "val", HOLDOUT), gain(best, "test")])
    print(f"loop {s}: search half {rows[-1][0]:+.1f}, holdout read once {rows[-1][1]:+.1f} "
          f"[{100 * held.interval.low:+.1f}, {100 * held.interval.high:+.1f}], "
          f"fresh test {rows[-1][2]:+.2f}")
mean = np.mean(rows, axis=0)
print(f"mean:   search half {mean[0]:+.1f}, holdout read once {mean[1]:+.1f}, "
      f"fresh test {mean[2]:+.2f}")
