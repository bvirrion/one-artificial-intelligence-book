"""How good must the surrogate be? Gaussian processes on all 14 descriptors and on only the
first four (size and elements): each one's error on candidates it was not fitted to, from
50 random measurements, and the hours its loop takes to a hit. Last, the error of predicting
the mean of the 50 for everything."""
import numpy as np
import simlab

full = simlab.Lab()
for name, cols in (("all 14 descriptors", slice(None)), ("size and elements", slice(0, 4))):
    lab = simlab.Lab()
    lab.x = full.x[:, cols]
    errors = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        fit = rng.permutation(len(lab.truth))[:50]
        model = simlab._fit("gp", lab.x[fit], lab.truth[fit], seed)
        rest = np.setdiff1d(np.arange(len(lab.truth)), fit)
        errors.append(np.abs(model.predict(lab.x[rest]) - lab.truth[rest]).mean())
    runs = (simlab.closed_loop(lab, 1000, np.random.default_rng(s), stop_at_hit=True)[0]
            for s in range(100))
    hours = [simlab.hours_to_hit(lab, order) for order in runs]
    print(f"{name:18s}: error {np.mean(errors):.3f} (spread {lab.truth.std():.3f}); hours to "
          f"a hit, median {np.median(hours):.0f}, mean {np.mean(hours):.1f}")
errors = []
for seed in range(20):                         # the same 20 draws, predicted by their mean
    fit = np.random.default_rng(seed).permutation(len(full.truth))[:50]
    rest = np.setdiff1d(np.arange(len(full.truth)), fit)
    errors.append(np.abs(full.truth[fit].mean() - full.truth[rest]).mean())
print(f"{'the mean of the 50':18s}: error {np.mean(errors):.3f}")
