"""Exercise 7: centre x before VI, then map the answer back; the narrow intervals of s09 come back to size."""
import numpy as np
from s02_laplace import W0, W1, grid_truth, make_data
from s08_vi import fit_vi

Z90 = 1.6449


def main():
    x, y = make_data()
    xs = x + 1.0
    c = xs.mean()
    p, _, cov_ab, _ = grid_truth(xs - c, y)  # the model a + b (x - c), prior N(0, 4) on a and on b
    m, s, _, _ = fit_vi(xs - c, y)
    A = np.array([[1.0, -c], [0.0, 1.0]])  # back to the original weights: w0 = a - b c, w1 = b
    mean_q, cov_q = A @ m, A @ np.diag(s**2) @ A.T
    G0, G1 = W0 - c * W1, W1  # each grid point's (w0, w1)
    mean_p = np.array([(p * G0).sum(), (p * G1).sum()])
    sd_p = np.sqrt([(p * (G0 - mean_p[0]) ** 2).sum(), (p * (G1 - mean_p[1]) ** 2).sum()])
    sd_q = np.sqrt(np.diag(cov_q))
    hold = [p[np.abs(G - mean_q[j]) <= Z90 * sd_q[j]].sum() for j, G in enumerate((G0, G1))]
    rho_ab = cov_ab[0, 1] / np.sqrt(cov_ab[0, 0] * cov_ab[1, 1])
    return round(c, 3), round(rho_ab, 3), np.round(sd_q / sd_p, 3).tolist(), np.round(hold, 3).tolist()


if __name__ == "__main__":
    print(main())
