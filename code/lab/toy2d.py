"""Two-dimensional data sets with exact answers (Book 12, ch. 1, 9-16).

Every data set is a mixture of isotropic Gaussians, so its density, its score, the score of any
noised version and the best possible diffusion denoiser and flow velocity are all closed forms.
They are the oracles the lab tests and the chapters compare learned models against.

Conventions as in lab.diffusion and lab.flowmatch: points are (B, 2), t = 0 the data and t = 1
the noise, every random draw from the torch.Generator passed in. Computation is in float64;
results come back in the dtype of the input.
"""
import math
from dataclasses import dataclass

import torch

NAMES = ("gaussian", "two_modes", "ring8", "grid25", "moons", "spiral")


@dataclass(frozen=True)
class Mixture:
    """sum_i weights[i] N(means[i], stds[i]^2 I) in D dimensions."""

    weights: torch.Tensor  # (K,)
    means: torch.Tensor  # (K, D)
    stds: torch.Tensor  # (K,)

    @property
    def K(self):
        return len(self.weights)

    def scaled(self, a, s):
        """The law of a X + s Z, X from this mixture and Z ~ N(0, I) independent."""
        return Mixture(self.weights, a * self.means, torch.sqrt(a ** 2 * self.stds ** 2 + s ** 2))

    def convolved(self, sigma):
        """The law of X + sigma Z."""
        return self.scaled(1.0, sigma)

    def _log_parts(self, x):
        """log(w_i N(x; m_i, s_i^2 I)) -> (B, K), in float64."""
        x = x.double()
        D = x.shape[1]
        d2 = ((x[:, None, :] - self.means[None]) ** 2).sum(dim=2)
        var = self.stds ** 2
        return torch.log(self.weights)[None] - 0.5 * (d2 / var + D * torch.log(2 * math.pi * var))

    def log_density(self, x):
        return torch.logsumexp(self._log_parts(x), dim=1).to(x.dtype)

    def responsibilities(self, x):
        """p(component i | x) -> (B, K)."""
        return torch.softmax(self._log_parts(x), dim=1).to(x.dtype)

    def score(self, x):
        """The gradient of log density at x -> (B, D)."""
        r = torch.softmax(self._log_parts(x), dim=1)
        per = (self.means[None] - x.double()[:, None, :]) / (self.stds ** 2)[None, :, None]
        return (r[:, :, None] * per).sum(dim=1).to(x.dtype)

    def sample(self, n, generator):
        """n points: component ids first, then the Gaussian noise, both from generator."""
        idx = torch.multinomial(self.weights, n, replacement=True, generator=generator)
        z = torch.randn(n, self.means.shape[1], generator=generator, dtype=torch.float64)
        return (self.means[idx] + self.stds[idx, None] * z).float()

    def sample_labelled(self, n, generator):
        """(points, component ids), drawn exactly as sample draws them."""
        idx = torch.multinomial(self.weights, n, replacement=True, generator=generator)
        z = torch.randn(n, self.means.shape[1], generator=generator, dtype=torch.float64)
        return (self.means[idx] + self.stds[idx, None] * z).float(), idx


def _mix(weights, means, stds):
    w = torch.as_tensor(weights, dtype=torch.float64)
    m = torch.as_tensor(means, dtype=torch.float64)
    s = torch.as_tensor(stds, dtype=torch.float64).expand(len(w)).clone()
    return Mixture(w / w.sum(), m, s)


def mixture(name):
    """The named data set. All have most of their mass within about 3 of the origin."""
    if name == "gaussian":
        return _mix([1.0], [[1.0, -0.5]], [0.5])
    if name == "two_modes":  # unequal weights: does a model keep the small mode at its share?
        return _mix([0.8, 0.2], [[-1.5, 0.0], [1.5, 0.0]], [0.3])
    if name == "ring8":
        a = torch.arange(8, dtype=torch.float64) * math.pi / 4
        return _mix(torch.ones(8), 2.0 * torch.stack([a.cos(), a.sin()], 1), [0.1])
    if name == "grid25":
        g = torch.linspace(-2, 2, 5, dtype=torch.float64)
        return _mix(torch.ones(25), torch.cartesian_prod(g, g), [0.05])
    if name == "moons":
        a = torch.linspace(0, math.pi, 24, dtype=torch.float64)
        upper = torch.stack([a.cos(), a.sin()], 1) - torch.tensor([0.5, 0.25], dtype=torch.float64)
        lower = torch.stack([1 - a.cos(), -a.sin()], 1) - torch.tensor([0.5, -0.25],
                                                                      dtype=torch.float64)
        return _mix(torch.ones(48), 1.5 * torch.cat([upper, lower]), [0.08])
    if name == "spiral":
        u = torch.linspace(0.15, 1.0, 48, dtype=torch.float64)
        a = 3 * math.pi * u
        return _mix(u, 2.6 * u[:, None] * torch.stack([a.cos(), a.sin()], 1), [0.07])
    raise ValueError(f"unknown data set {name!r}; choose from {NAMES}")


def sample(name, n, generator):
    return mixture(name).sample(n, generator)


def diffusion_oracle(mix, schedule, target="eps"):
    """The best possible denoiser for data from mix under lab.diffusion's schedule: a model
    callable whose output is E[target | x_k], from the exact score of the noised mixture."""
    def model(x, t, cond=None):
        k = (t.double() * schedule.T).round().long()
        out = torch.empty_like(x)
        for kk in k.unique().tolist():
            rows = k == kk
            ab = float(schedule.alpha_bar[kk])
            a, s = math.sqrt(ab), math.sqrt(1 - ab)
            xr = x[rows]
            if s == 0:
                eps = torch.zeros_like(xr)
            else:
                eps = -s * mix.scaled(a, s).score(xr)
            x0 = (xr - s * eps) / a if a > 0 else _posterior_mean(mix, xr, a, s)
            out[rows] = {"eps": eps, "x0": x0, "v": a * eps - s * x0}[target]
        return out
    return model


def _posterior_mean(mix, x, a, s):
    """E[X | a X + s Z = x], exactly, component by component -> (B, D)."""
    m = mix.scaled(a, s)
    r = torch.softmax(m._log_parts(x), dim=1)  # (B, K)
    var = m.stds ** 2  # (K,)
    gain = (a * mix.stds ** 2 / var)[None, :, None]
    per = mix.means[None] + gain * (x.double()[:, None, :] - a * mix.means[None])
    return (r[:, :, None] * per).sum(dim=1).to(x.dtype)


def velocity_oracle(mix):
    """The best possible flow-matching velocity E[noise - x0 | x_t] for data from mix on the
    straight path x_t = (1 - t) x0 + t noise: a callable velocity(x, t, cond=None).
    At t = 1 the point is pure noise, so E[x0] is the mixture's mean; at t = 0 it is the data,
    so E[noise] = 0."""
    def velocity(x, t, cond=None):
        out = torch.empty_like(x)
        for tt in t.unique().tolist():
            rows = t == tt
            xr = x[rows]
            a, s = 1.0 - tt, tt
            if a > 0:
                x0 = _posterior_mean(mix, xr, a, s)
            else:
                x0 = (mix.weights[:, None] * mix.means).sum(0).to(xr.dtype).expand_as(xr)
            noise = (xr - a * x0) / s if s > 0 else torch.zeros_like(xr)
            out[rows] = noise - x0
        return out
    return velocity


def modes_covered(samples, mix, radius=3.0, min_share=0.25):
    """How a set of samples covers the mixture's components.

    A sample is of high quality if it lies within radius * std of its nearest component mean.
    A component is covered if it holds at least min_share of the high-quality samples its weight
    would give it. Returns {"modes", "of", "quality", "counts"}.
    """
    x = samples.double()
    d = torch.cdist(x, mix.means)  # (n, K)
    nearest = d.argmin(dim=1)
    good = d.gather(1, nearest[:, None])[:, 0] <= radius * mix.stds[nearest]
    counts = torch.bincount(nearest[good], minlength=mix.K)
    expected = len(x) * mix.weights
    return {"modes": int((counts >= min_share * expected).sum()), "of": mix.K,
            "quality": float(good.double().mean()), "counts": counts.tolist()}


def density_grid(mix, lim=3.0, n=200):
    """(xs, ys, density (n, n)) on [-lim, lim]^2, rows indexed by y, for contour figures."""
    xs = torch.linspace(-lim, lim, n, dtype=torch.float64)
    X, Y = torch.meshgrid(xs, xs, indexing="xy")
    pts = torch.stack([X.flatten(), Y.flatten()], 1)
    return xs, xs, mix.log_density(pts).exp().view(n, n)
