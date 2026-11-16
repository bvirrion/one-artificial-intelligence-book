"""Exercise 5: which classes enter the mean of mean IoU. A perfect class map of scene 0, a single
circle, with a few background pixels relabelled as a square, which the scene does not contain."""
import _load  # noqa: F401
import numpy as np
from lab.detscenes import make_scene
from segnets import class_map, mean_iou

truth = class_map(make_scene(0))
print("classes in the truth:", sorted(np.unique(truth).tolist()))
for n in (0, 1, 5, 50):
    pred = truth.copy()
    pred[0, :n] = 2                                    # n pixels of the top row called a square
    union_rule, per_class = mean_iou(pred, truth)
    present = [per_class[c] for c in np.unique(truth)]
    print(f"{n:2d} pixels of an absent class: mean over classes seen in either map {union_rule:.3f},"
          f" over classes in the truth {np.mean(present):.3f}")
