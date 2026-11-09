import numpy as np

nan = float("nan")
print("min([nan, 1, 2]):", min([nan, 1.0, 2.0]))
print("min([1, nan, 2]):", min([1.0, nan, 2.0]))
print("sorted([3, nan, 1]):", sorted([3.0, nan, 1.0]))
print("np.min:", np.min([1.0, nan, 2.0]))
print("np.nanmin:", np.nanmin([1.0, nan, 2.0]))


def best_so_far(losses):
    best = losses[0]
    for loss in losses:
        if loss < best:
            best = loss
    return best


print("nan at the start:", best_so_far([nan, 0.9, 0.5, 0.2]))
print("nan in the middle:", best_so_far([0.9, 0.5, nan, 0.2]))
