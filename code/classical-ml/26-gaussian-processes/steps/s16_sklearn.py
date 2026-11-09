import numpy as np
from s05_noise import condition, rbf, sample
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

if __name__ == "__main__":
    x, y = sample()
    grid = np.linspace(0, 12, 50)
    mean, cov = condition(x, y, grid, rbf, noise=0.3)
    kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * RBF(1.0, length_scale_bounds="fixed")
    gp = GaussianProcessRegressor(kernel, alpha=0.3**2 + 1e-10, optimizer=None).fit(x[:, None], y)
    m2, s2 = gp.predict(grid[:, None], return_std=True)
    print(f"largest difference: mean {np.abs(mean - m2).max():.1e}, sd {np.abs(np.sqrt(np.diag(cov)) - s2).max():.1e}")
    print(f"scikit-learn's log evidence {gp.log_marginal_likelihood_value_:.6f}")
