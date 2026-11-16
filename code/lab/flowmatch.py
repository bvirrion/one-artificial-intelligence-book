"""Flow matching on the straight path from data to noise (Book 12, ch. 15 and 16).

The same conventions as lab.diffusion: x has any shape (B, ...), the model is called
velocity(x, t, cond) with t a float tensor (B,) in [0, 1], t = 0 the data and t = 1 the noise,
and every random draw comes from the torch.Generator passed in.

The path is x_t = (1 - t) x0 + t noise, so its velocity is noise - x0: the model learns where a
point is moving as t grows, and sampling integrates it from t = 1 down to t = 0.
"""
import torch

from lab.denoisers import drop_cond

METHODS = {"euler": 1, "midpoint": 2, "heun": 2, "rk4": 4}  # model calls per step


def _bt(t, like):
    return t.to(like.dtype).view(-1, *[1] * (like.ndim - 1))


def linear_path(x0, noise, t):
    """(x_t, v): the point at time t (B,) on the straight path, and its velocity noise - x0."""
    tt = _bt(t, x0)
    return (1 - tt) * x0 + tt * noise, noise - x0


def sample_t(n, generator, t_dist="uniform", mean=0.0, std=1.0):
    """Training times: uniform in [0, 1], or "logit_normal": sigmoid(mean + std * N(0, 1)),
    which puts more weight on the middle of the path (Esser et al. 2024)."""
    if t_dist == "uniform":
        return torch.rand(n, generator=generator)
    if t_dist == "logit_normal":
        return torch.sigmoid(mean + std * torch.randn(n, generator=generator))
    raise ValueError(f"t_dist must be 'uniform' or 'logit_normal', not {t_dist!r}")


def fm_loss(model, x0, generator, cond=None, t_dist="uniform", p_uncond=0.0, null_cond=None,
            t=None, noise=None, reduction="mean"):
    """Mean squared error between model(x_t, t, cond) and noise - x0.

    Draws, in this order from generator: t (unless given), the noise (unless given; pass the
    paired noise for reflow), then which rows lose their condition (probability p_uncond).
    """
    B = len(x0)
    if t is None:
        t = sample_t(B, generator, t_dist)
    if noise is None:
        noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype)
    if p_uncond > 0 and cond is not None:
        drop = torch.rand(B, generator=generator) < p_uncond
        cond = drop_cond(cond, model.null_cond(B) if null_cond is None else null_cond, drop)
    x_t, v = linear_path(x0, noise, t)
    per_example = ((model(x_t, t, cond) - v) ** 2).reshape(B, -1).mean(dim=1)
    return per_example if reduction == "none" else per_example.mean()


def _v(velocity, x, t, cond):
    return velocity(x, torch.full((len(x),), float(t), dtype=torch.float32), cond)


def ode_step(velocity, x, t, t_next, method="euler", cond=None):
    """One step of dx/dt = velocity(x, t) from t to t_next (either direction)."""
    h = t_next - t
    if method == "euler":
        return x + h * _v(velocity, x, t, cond)
    if method == "midpoint":
        return x + h * _v(velocity, x + 0.5 * h * _v(velocity, x, t, cond), t + 0.5 * h, cond)
    if method == "heun":
        v1 = _v(velocity, x, t, cond)
        v2 = _v(velocity, x + h * v1, t_next, cond)
        return x + 0.5 * h * (v1 + v2)
    if method == "rk4":
        k1 = _v(velocity, x, t, cond)
        k2 = _v(velocity, x + 0.5 * h * k1, t + 0.5 * h, cond)
        k3 = _v(velocity, x + 0.5 * h * k2, t + 0.5 * h, cond)
        k4 = _v(velocity, x + h * k3, t_next, cond)
        return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    raise ValueError(f"method must be one of {tuple(METHODS)}, not {method!r}")


def ode_sample(velocity, shape, generator, steps=50, method="euler", cond=None, x_init=None,
               time_grid=None, return_path=False):
    """Integrate from x_init (noise drawn from generator unless given) along time_grid, which
    is linspace(1, 0, steps + 1) by default. A grid from 0 to 1 with the data as x_init maps
    data to noise. The cost is steps * METHODS[method] model calls."""
    grid = torch.linspace(1, 0, steps + 1, dtype=torch.float64).tolist() if time_grid is None \
        else [float(v) for v in time_grid]
    with torch.no_grad():
        x = torch.randn(shape, generator=generator) if x_init is None else x_init
        path = [x]
        for t, t_next in zip(grid[:-1], grid[1:], strict=True):
            x = ode_step(velocity, x, t, t_next, method, cond)
            path.append(x)
    return (x, path) if return_path else x


def reflow_pairs(velocity, shape, generator, steps=100, method="euler", cond=None):
    """(noise, x): fresh noise and where the current flow takes it. Training a new flow on
    these pairs (fm_loss with x0=x, noise=noise) straightens it (Liu, Gong and Liu 2023)."""
    noise = torch.randn(shape, generator=generator)
    return noise, ode_sample(velocity, shape, generator, steps, method, cond, x_init=noise)


def straightness(velocity, x_init, steps=100, cond=None):
    """Per example (B,): the mean over Euler steps of the mean squared difference between the
    straight displacement x_init - x_end and the velocity along the path. Zero means a
    straight path, which one Euler step would follow exactly."""
    grid = torch.linspace(1, 0, steps + 1, dtype=torch.float64).tolist()
    with torch.no_grad():
        x, vs = x_init, []
        for t, t_next in zip(grid[:-1], grid[1:], strict=True):
            v = _v(velocity, x, t, cond)
            vs.append(v)
            x = x + (t_next - t) * v
        d = x_init - x
        dev = torch.stack([((d - v) ** 2).reshape(len(x), -1).mean(dim=1) for v in vs])
    return dev.mean(dim=0)


def ot_couple(x0, noise):
    """noise reordered to minimise the total squared distance to x0 within the batch
    (minibatch optimal transport, Tong et al. 2024). Exact, by the Hungarian algorithm."""
    from scipy.optimize import linear_sum_assignment

    cost = torch.cdist(x0.reshape(len(x0), -1).double(), noise.reshape(len(noise), -1).double())
    rows, cols = linear_sum_assignment((cost ** 2).numpy())
    return noise[torch.as_tensor(cols)[torch.as_tensor(rows).argsort()]]
