import numpy as np
from s05_gmm import fit, groups

if __name__ == "__main__":
    X, _ = groups()
    finals = []
    for seed in range(50):
        try:
            finals.append(fit(X, 3, seed=seed, floor=1e-6)[2][-1])
        except np.linalg.LinAlgError:
            finals.append(np.nan)
    finals = np.array(finals)
    best = np.nanmax(finals)
    print(f"50 starts: best log-likelihood {best:.2f}, worst {np.nanmin(finals):.2f}, failed {np.isnan(finals).sum()}")
    print(f"share within 0.01 of the best: {np.mean(finals > best - 0.01):.2f}")
    print("distinct end points:", sorted({float(round(f, 1)) for f in finals if np.isfinite(f)}, reverse=True))
