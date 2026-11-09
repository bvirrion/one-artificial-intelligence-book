import numpy as np
from s02_laplace import W0, W1, grid_truth, laplace, make_data
from s08_vi import fit_vi

Z90 = 1.6449  # a Gaussian puts 90 percent of its mass within 1.6449 standard deviations of its mean

if __name__ == "__main__":
    x, y = make_data()
    for shift in (0.0, 1.0):  # the same thirty points, with x measured from 0 and then from -1
        p, mean, cov, log_ev = grid_truth(x + shift, y)
        sd = np.sqrt(np.diag(cov))
        rho = cov[0, 1] / sd[0] / sd[1]
        m, s, bound, _ = fit_vi(x + shift, y)
        w, cov_l, _, _ = laplace(x + shift, y)
        s_l = np.sqrt(np.diag(cov_l))
        vi = [p[np.abs(G - m[j]) <= Z90 * s[j]].sum() for j, G in enumerate((W0, W1))]  # true mass inside
        lap = [p[np.abs(G - w[j]) <= Z90 * s_l[j]].sum() for j, G in enumerate((W0, W1))]
        print(f"x + {shift:.0f}: correlation {rho:6.3f}; VI sd / true sd {np.round(s / sd, 3)},"
              f" sqrt(1 - rho^2) = {np.sqrt(1 - rho**2):.3f}; ELBO gap {log_ev - bound:.3f}")
        print(f"       90% intervals hold: VI {np.round(vi, 3)}, Laplace {np.round(lap, 3)}")
