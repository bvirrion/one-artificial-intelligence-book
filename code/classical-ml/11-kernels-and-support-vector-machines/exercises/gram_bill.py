"""Weekend problem: what the kernel method costs against n, measured as far as is safe, then computed beyond."""
import math
import time

import common  # noqa: F401
import numpy as np
from sklearn.kernel_approximation import RBFSampler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC

MEMORY_GB = 19
PROCESS_CAP_GB = 1.5


def table(n, seed=0, columns=10):
    """A generated table: the label is the sign of a smooth bend, plus noise, so that a straight line falls short."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, columns))
    score = np.sin(1.5 * X[:, 0]) + np.cos(1.5 * X[:, 1]) * X[:, 2] + 0.3 * rng.normal(size=n)
    return X, (score > 0).astype(int)


def timed(model, X, y, Xt, yt):
    start = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - start, float(model.score(Xt, yt))


def gram_time(X, chunk=1000):
    """Build the whole Gram matrix, in chunks, into 8 bytes per entry. The caller keeps it under the cap."""
    start = time.perf_counter()
    K = np.empty((len(X), len(X)))
    norms = (X**2).sum(axis=1)
    for i in range(0, len(X), chunk):
        part = X[i : i + chunk]
        K[i : i + chunk] = np.exp(-0.1 * (norms[i : i + chunk, None] + norms[None, :] - 2 * part @ X.T))
    return time.perf_counter() - start, K.nbytes / 1e9


def slope(ns, times):
    return float(np.polyfit(np.log(ns), np.log(times), 1)[0])


def main(sizes=(1000, 2000, 4000, 8000, 16000)):
    Xt, yt = table(4000, seed=9)
    rows = []
    for n in sizes:
        X, y = table(n)
        safe = 8 * n * n / 1e9 < PROCESS_CAP_GB
        gram = gram_time(X)[0] if safe else float("nan")
        rbf = timed(SVC(kernel="rbf", gamma=0.1), X, y, Xt, yt)
        linear = timed(LinearSVC(dual=False), X, y, Xt, yt)
        sampled = timed(make_pipeline(RBFSampler(gamma=0.1, n_components=500, random_state=0), LinearSVC(dual=False)),
                        X, y, Xt, yt)
        rows.append((n, 8 * n * n / 1e9, gram, *rbf, *linear, *sampled))
    return rows


def limits():
    return {f: int(math.sqrt(f * 1e9 / 8)) for f in (PROCESS_CAP_GB, 4, MEMORY_GB)}


if __name__ == "__main__":
    rows = main()
    print("n      Gram GB  build s  rbf s  acc    linear s  acc    sampled s  acc  (laptop)")
    for r in rows:
        print(f"{r[0]:6d} {r[1]:7.3f} {r[2]:7.2f} {r[3]:7.2f} {r[4]:.3f} {r[5]:8.3f} {r[6]:.3f} {r[7]:9.3f} {r[8]:.3f}")
    later = rows[1:]  # the first fit also pays for loading code
    ns = [r[0] for r in later]
    print(f"slopes: rbf {slope(ns, [r[3] for r in later]):.2f}  linear {slope(ns, [r[5] for r in later]):.2f}"
          f"  sampled {slope(ns, [r[7] for r in later]):.2f}")
    print("largest n whose Gram matrix fits:", limits())
