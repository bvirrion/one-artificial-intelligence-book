"""The regression suite: a golden set of 200 scenes, fixed once, and a test that fails
when a candidate detector's mAP on any knob value drops below the reference's by more than
the noise, judged by a paired bootstrap over the same scenes. Then the oversampled model's
change on grey, on the golden set and on the 2,000 test scenes."""
import numpy as np
from lab.detection import mean_ap
from smalldet import CLASSES, KNOBS, detect, sliced, test_set, trained

golden = sliced(200, seed=3)


def paired_drop(ref, new, scenes, idx, boots=200, seed=0):
    """mAP change from ref to new on scenes idx, and its 95 % interval, resampling scenes."""
    gts = [(scenes[i].boxes, scenes[i].labels) for i in idx]

    def score(found, j):
        return mean_ap([found[idx[k]] for k in j], [gts[k] for k in j], CLASSES)[0]

    rng = np.random.default_rng(seed)
    every = np.arange(len(idx))
    draws = [score(new, j) - score(ref, j)
             for j in (rng.integers(0, len(idx), len(idx)) for _ in range(boots))]
    return score(new, every) - score(ref, every), np.percentile(draws, [2.5, 97.5])


def suite(ref, new):
    failures = []
    for knob, values in KNOBS.items():
        for v in values:
            idx = [i for i, s in enumerate(golden) if s.slice[knob] == v]
            change, (lo, hi) = paired_drop(ref, new, golden, idx)
            if hi < 0:
                failures.append(f"{v} {change:+.3f} ({lo:+.3f} to {hi:+.3f})")
    return failures


ref = detect(trained(), golden)
WORST = ("small", "grey", "texture", "crowded")
candidates = [("oversampled", trained(oversample=WORST)), ("16 x 16", trained(grid=16))]
for name, model in candidates:
    failures = suite(ref, detect(model, golden))
    print(f"{name:>11}: {'FAIL ' + '; '.join(failures) if failures else 'pass'}")
print("grey, oversampled minus first, with its paired 95 % interval:")
for name, scenes in (("golden set", golden), ("test set", test_set())):
    idx = [i for i, s in enumerate(scenes) if s.slice["colour"] == "grey"]
    a, b = detect(trained(), scenes), detect(candidates[0][1], scenes)
    change, (lo, hi) = paired_drop(a, b, scenes, idx)
    print(f"  {name}, {len(idx)} scenes: {change:+.3f} ({lo:+.3f} to {hi:+.3f})")
