import numpy as np
from s06_coverage import coverage

if __name__ == "__main__":
    at = np.array([2.0, 4.0, 6.0, 10.0])
    full, noise_only = coverage(at), coverage(at, weights=False)
    print("x                          " + "".join(f"{x:8.0f}" for x in at))
    print("both kinds of uncertainty  " + "".join(f"{c:8.3f}" for c in full))
    print("noise only                 " + "".join(f"{c:8.3f}" for c in noise_only))
