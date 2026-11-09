import numpy as np
from s06_gallery import kmeans
from s08_silhouette import silhouette

if __name__ == "__main__":
    X = np.random.default_rng(0).uniform(0, 7, (300, 2))  # generated: no groups at all
    print(" k   inertia   silhouette   (300 uniform points, no groups)")
    for k in range(1, 9):
        centres, labels, history = kmeans(X, k)
        score = f"{silhouette(X, labels):.3f}" if k > 1 else "  -  "
        print(f"{k:2d} {history[-1]:9.1f}   {score}")
