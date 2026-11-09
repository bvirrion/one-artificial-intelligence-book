import numpy as np
from s01_prior import draw, rbf

if __name__ == "__main__":
    x = np.linspace(0, 10, 200)  # a finer grid, for a smoother picture
    K = rbf(x, x)
    eig = np.linalg.eigvalsh(K)
    print(f"{len(x)} inputs; smallest eigenvalue {eig.min():.1e}; {np.sum(eig < 0)} eigenvalues below zero")
    f = draw(K, 5)
