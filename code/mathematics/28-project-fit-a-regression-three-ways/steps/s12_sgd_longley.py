"""SGD on Longley, columns standardised: full batches against minibatches of 4."""
import numpy as np
from s01_fitters import digits
from s02_sgd import fit_sgd
from s04_nist import load

certified, y, predictors = load("Longley")
mean, spread = predictors.mean(axis=0), predictors.std(axis=0)
z = np.column_stack([np.ones(len(y)), (predictors - mean) / spread])


def in_original_units(b):
    slopes = b[1:] / spread
    return np.concatenate([[b[0] - slopes @ mean], slopes])


curvatures = np.linalg.eigvalsh(2 * z.T @ z / len(y))
print(f"condition number of z {np.linalg.cond(z):.0f}; curvature ratio {curvatures[-1] / curvatures[0]:.0f}")
runs = (("full batch, rate 1.5/L", 1.5, 16, 200_000), ("batch 4,    rate 0.5/L", 0.5, 4, 50_000),
        ("batch 4,    rate 0.1/L", 0.1, 4, 50_000))
for label, rate, batch, passes in runs:
    record = []
    fit_sgd(z, y, rate=rate / curvatures[-1], epochs=passes, batch=batch, record=record)
    reached = [f"{p:>7,}: {digits(in_original_units(record[p - 1]), certified):5.2f}"
               for p in (1_000, 10_000, 50_000, 200_000) if p <= passes]
    print(f"{label}, digits after", "   ".join(reached))
