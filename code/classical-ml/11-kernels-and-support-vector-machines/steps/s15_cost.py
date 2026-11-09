import resource
import time

from s10_rings import rings
from sklearn.svm import SVC

print("rows     Gram matrix  fit (laptop, seconds)")
for n in (1000, 2000, 4000, 8000, 16000):
    X, y, _, _ = rings(n, noise=0.15)
    start = time.perf_counter()
    SVC(C=1.0, kernel="rbf", gamma=2.0).fit(X, y)
    print(f"{n:5d} {8 * n * n / 1e9:9.3f} GB {time.perf_counter() - start:12.4f}")
print(f"peak memory of this process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
