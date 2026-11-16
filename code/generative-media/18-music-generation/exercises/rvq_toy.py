"""Exercise 5: residual vector quantisation by hand on 2,000 points of a 2-D Gaussian, with one
to four codebooks of 4 codes, each fitted by k-means to what the previous ones left; against
one codebook of 4, 16, 64 and 256 codes, the same number of bits."""
import numpy as np


def kmeans(x, k, rng, iters=20):
    centres = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        idx = ((x[:, None] - centres) ** 2).sum(-1).argmin(1)
        centres = np.array([x[idx == j].mean(0) if (idx == j).any() else centres[j]
                            for j in range(k)])
    return centres, ((x[:, None] - centres) ** 2).sum(-1).argmin(1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 2))
    residual = x.copy()
    print("bits   RVQ, 4 codes a book   one book of 2^bits codes")
    for q in range(1, 5):
        centres, idx = kmeans(residual, 4, rng)
        residual = residual - centres[idx]
        flat, fidx = kmeans(x, 4**q, rng)
        flat_error = np.mean(((x - flat[fidx]) ** 2).sum(1))
        print(f"{2 * q:4d}   {np.mean((residual**2).sum(1)):19.3f}   {flat_error:24.3f}")
