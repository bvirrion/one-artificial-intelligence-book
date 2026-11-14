import numpy as np
from lab.evalstats import paired_diff
from recipes import BASE, accuracy, research, trial


def validation(recipe):
    """The loop's score: accuracy on the 200 validation images."""
    return accuracy(trial(recipe)["val"])


def bits(recipe, part):
    return [int(b) for b in trial(recipe)[part]]


def gains(best):
    """Gain over the start, in points: on validation, and on the 1,197 fresh test images."""
    return [100 * (accuracy(trial(best)[p]) - accuracy(trial(BASE)[p]))
            for p in ("val", "test")]


best = research(validation, tries=300)[-1]["best"]
test = paired_diff(bits(best, "test"), bits(BASE, "test"))
print(f"loop 0: validation +{gains(best)[0]:.1f} points, fresh test +{gains(best)[1]:.2f} "
      f"[{100 * test.interval.low:+.2f}, {100 * test.interval.high:+.2f}]")
loops = np.array([gains(research(validation, seed=s)[-1]["best"]) for s in range(5)])
claimed, fresh = loops.mean(axis=0)
print(f"5 loops: validation +{claimed:.2f} points, fresh test +{fresh:.2f}: "
      f"{fresh / claimed:.0%} of the claimed gain survives")
