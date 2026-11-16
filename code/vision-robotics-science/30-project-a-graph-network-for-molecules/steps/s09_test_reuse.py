"""The test-set reuse trap. Thirty-one trained networks exist for the scaffold split (the
default, the ablations, the variant with distances). Choose one by its error on part A of the
test set and report that error: how far is it from the same network's error on the rest, B?
Repeated over 200 random parts A of each size; choosing by validation for comparison."""
import numpy as np
import qm9
import runs

gaps = runs.gaps()
valid = qm9.split("scaffold")[1]
candidates = [runs.network("scaffold", s, **c) for c in ({}, {"geo": True}) for s in range(5)]
for change in ({"layers": 1}, {"layers": 2}, {"layers": 6}, {"how": "mean"}, {"how": "max"},
               {"pool": "sum"}, {"pool": "mean"}):
    candidates += [runs.network("scaffold", s, **change) for s in range(3)]
errs = np.array([runs.errors(c, "scaffold") for c in candidates])     # (31, 2000)
val = [np.abs(np.array(c["pred"])[valid] - gaps[valid]).mean() for c in candidates]
by_val = int(np.argmin(val))
rng = np.random.default_rng(9)
print(f"{len(candidates)} networks; chosen by validation: number {by_val}")
for n in (1000, 200, 50):
    reported, real, honest = [], [], []
    for _ in range(200):
        a = np.zeros(errs.shape[1], bool)
        a[rng.choice(errs.shape[1], n, replace=False)] = True
        k = int(np.argmin(errs[:, a].mean(1)))
        reported.append(errs[k, a].mean())
        real.append(errs[k, ~a].mean())
        honest.append(errs[by_val, ~a].mean() - errs[by_val, a].mean())
    shown, true = np.mean(reported), np.mean(real)
    print(f"A of {n:4d}: reported {shown:.3f}, on B {true:.3f}, flattered by "
          f"{true - shown:+.3f}; by validation {np.mean(honest):+.3f}")
