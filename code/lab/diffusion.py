"""Denoising diffusion: schedules, the forward process, the loss and the samplers (Book 12).

Conventions, shared with lab.flowmatch and every book that calls them:
- a step index k runs from 0 (the data) to T (all noise); every Schedule array has T + 1
  entries, indexed by k, with alpha_bar[0] = 1;
- the model is called model(x, t, cond) with t = k / T, a float tensor (B,) in [0, 1];
- x has any shape (B, ...): points (B, D), images (B, C, H, W), clips (B, F, C, H, W),
  sequences (B, C, L); per-example numbers broadcast over the trailing axes;
- the model predicts one target: "eps" (the noise), "x0" (the clean data) or "v"
  (sqrt(alpha_bar) eps - sqrt(1 - alpha_bar) x0);
- every random draw comes from the torch.Generator passed in; no function here builds a network.
"""
import math
from dataclasses import dataclass

import torch

from lab.denoisers import drop_cond

TARGETS = ("eps", "x0", "v")


@dataclass(frozen=True)
class Schedule:
    """betas (T + 1,) in float64, betas[0] = 0; everything else is derived from them."""

    betas: torch.Tensor

    @property
    def T(self):
        return len(self.betas) - 1

    @property
    def alphas(self):
        return 1.0 - self.betas

    @property
    def alpha_bar(self):
        return torch.cumprod(self.alphas, dim=0)

    def snr(self):
        """alpha_bar / (1 - alpha_bar) for k = 0..T; inf at k = 0."""
        ab = self.alpha_bar
        return ab / (1.0 - ab)


def schedule_from_alpha_bar(alpha_bar):
    """A Schedule from alpha_bar[1..T] (a decreasing sequence in [0, 1))."""
    ab = torch.cat([torch.ones(1, dtype=torch.float64),
                    torch.as_tensor(alpha_bar, dtype=torch.float64)])
    betas = torch.zeros_like(ab)
    betas[1:] = 1.0 - ab[1:] / ab[:-1]
    return Schedule(betas)


def linear_schedule(T=1000, beta_1=1e-4, beta_T=0.02):
    """Betas rising linearly from beta_1 to beta_T (Ho, Jain and Abbeel 2020)."""
    betas = torch.zeros(T + 1, dtype=torch.float64)
    betas[1:] = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
    return Schedule(betas)


def cosine_schedule(T=1000, s=0.008, max_beta=0.999):
    """alpha_bar = cos^2(((k / T + s) / (1 + s)) pi / 2), normalised, betas capped at max_beta
    (Nichol and Dhariwal 2021)."""
    k = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((k / T + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = torch.zeros(T + 1, dtype=torch.float64)
    betas[1:] = (1.0 - ab[1:] / ab[:-1]).clamp(max=max_beta)
    return Schedule(betas)


def zero_terminal_snr(schedule):
    """The schedule shifted and scaled so that alpha_bar[T] = 0 and alpha_bar[1] is unchanged
    (Lin et al. 2024, algorithm 1). betas[T] becomes 1: the last step keeps no signal, so an
    "eps" model cannot recover x0 from x_T; train with target "v" or "x0"."""
    r = schedule.alpha_bar[1:].sqrt()
    r0, rT = r[0].clone(), r[-1].clone()
    r = (r - rT) * r0 / (r0 - rT)
    return schedule_from_alpha_bar(r ** 2)


def k_to_t(k, T):
    """Step indices k (long) -> the model's float time t = k / T."""
    return k.to(torch.float32) / T


def _coef(values, k, like):
    """values[k] (B,) as a tensor shaped (B, 1, 1, ...) to broadcast over like."""
    return values[k].to(like.dtype).view(-1, *[1] * (like.ndim - 1))


def _ab(schedule, k, like):
    ab = _coef(schedule.alpha_bar, k, like)
    return ab.sqrt(), (1.0 - ab).sqrt()


def q_sample(schedule, x0, k, noise):
    """x_k = sqrt(alpha_bar_k) x0 + sqrt(1 - alpha_bar_k) noise; k long (B,)."""
    a, s = _ab(schedule, k, x0)
    return a * x0 + s * noise


def target_of(schedule, x0, k, noise, target):
    """What a model of this target should output at x_k = q_sample(schedule, x0, k, noise)."""
    if target == "eps":
        return noise
    if target == "x0":
        return x0
    if target == "v":
        a, s = _ab(schedule, k, x0)
        return a * noise - s * x0
    raise ValueError(f"target must be one of {TARGETS}, not {target!r}")


def v_target(schedule, x0, k, noise):
    return target_of(schedule, x0, k, noise, "v")


def predict_x0(schedule, x, k, out, target):
    """The clean data implied by the model output out at x_k."""
    a, s = _ab(schedule, k, x)
    if target == "eps":
        if bool((a == 0).any()):
            raise ValueError("alpha_bar is 0 at this step: an eps model cannot give x0; "
                             "use target 'v' or 'x0'")
        return (x - s * out) / a
    if target == "x0":
        return out
    if target == "v":
        return a * x - s * out
    raise ValueError(f"target must be one of {TARGETS}, not {target!r}")


def predict_eps(schedule, x, k, out, target):
    """The noise implied by the model output out at x_k."""
    a, s = _ab(schedule, k, x)
    if target == "eps":
        return out
    if target == "x0":
        if bool((s == 0).any()):
            raise ValueError("at k = 0 there is no noise to recover")
        return (x - a * out) / s
    if target == "v":
        return s * x + a * out
    raise ValueError(f"target must be one of {TARGETS}, not {target!r}")


def diffusion_loss(model, schedule, x0, generator, cond=None, target="eps", p_uncond=0.0,
                   null_cond=None, weight=None, k=None, noise=None, reduction="mean"):
    """Mean squared error between model(x_k, k / T, cond) and the target.

    Draws, in this order from generator: k uniform in 1..T (unless given), the noise (unless
    given), then which rows lose their condition (probability p_uncond; they get null_cond,
    or model.null_cond(B)). weight, if given, maps the per-example SNR (B,) to loss weights.
    reduction "none" returns the per-example loss (B,).
    """
    B = len(x0)
    if k is None:
        k = torch.randint(1, schedule.T + 1, (B,), generator=generator)
    if noise is None:
        noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype)
    if p_uncond > 0 and cond is not None:
        drop = torch.rand(B, generator=generator) < p_uncond
        cond = drop_cond(cond, model.null_cond(B) if null_cond is None else null_cond, drop)
    out = model(q_sample(schedule, x0, k, noise), k_to_t(k, schedule.T), cond)
    err = (out - target_of(schedule, x0, k, noise, target)) ** 2
    per_example = err.reshape(B, -1).mean(dim=1)
    if weight is not None:
        per_example = per_example * weight(schedule.snr()[k]).to(per_example.dtype)
    return per_example if reduction == "none" else per_example.mean()


def _call(model, x, k, T, cond):
    return model(x, torch.full((len(x),), k / T, dtype=torch.float32), cond)


def _clip(x0, clip_x0):
    return x0 if clip_x0 is None else x0.clamp(-clip_x0, clip_x0)


def ddpm_step(model, schedule, x, k, generator, cond=None, target="eps", clip_x0=None,
              variance="beta"):
    """One ancestral step from x_k to x_{k-1}: the posterior mean given the predicted x0,
    plus noise of variance beta_k ("beta") or the posterior variance ("posterior").
    No noise is drawn at k = 1."""
    kk = torch.full((len(x),), k, dtype=torch.long)
    x0 = _clip(predict_x0(schedule, x, kk, _call(model, x, k, schedule.T, cond), target),
               clip_x0)
    ab, ab_prev, beta = (float(v) for v in (schedule.alpha_bar[k], schedule.alpha_bar[k - 1],
                                              schedule.betas[k]))
    mean = (math.sqrt(ab_prev) * beta / (1 - ab)) * x0 + \
        (math.sqrt(1 - beta) * (1 - ab_prev) / (1 - ab)) * x
    if k == 1:
        return mean
    var = beta if variance == "beta" else beta * (1 - ab_prev) / (1 - ab)
    z = torch.randn(x.shape, generator=generator, dtype=x.dtype)
    return mean + math.sqrt(var) * z


def ddpm_sample(model, schedule, shape, generator, cond=None, target="eps", clip_x0=None,
                x_T=None, return_path=False, variance="beta"):
    """Ancestral sampling over all T steps from x_T (drawn from generator unless given)."""
    with torch.no_grad():
        x = torch.randn(shape, generator=generator) if x_T is None else x_T
        path = [x]
        for k in range(schedule.T, 0, -1):
            x = ddpm_step(model, schedule, x, k, generator, cond, target, clip_x0, variance)
            path.append(x)
    return (x, path) if return_path else x


def ddim_grid(T, steps, k_start=None):
    """The steps a DDIM run visits: round(linspace(k_start, 1, steps)), strictly decreasing."""
    k_start = T if k_start is None else k_start
    if not 1 <= steps <= k_start:
        raise ValueError(f"steps must be in 1..{k_start}")
    if steps == 1:
        return [k_start]
    grid = torch.linspace(k_start, 1, steps, dtype=torch.float64).round().long().tolist()
    return grid


def ddim_step(model, schedule, x, k, k_prev, generator, cond=None, target="eps", eta=0.0,
              clip_x0=None):
    """One DDIM step from x_k to x_{k_prev} (Song, Meng and Ermon 2021). eta = 0 is
    deterministic; eta = 1 with k_prev = k - 1 is the ancestral step with the posterior
    variance. Noise is drawn only when the step's sigma is not zero."""
    kk = torch.full((len(x),), k, dtype=torch.long)
    out = _call(model, x, k, schedule.T, cond)
    x0 = predict_x0(schedule, x, kk, out, target)
    if clip_x0 is not None:
        x0 = _clip(x0, clip_x0)
        a, s = math.sqrt(float(schedule.alpha_bar[k])), math.sqrt(1 - float(schedule.alpha_bar[k]))
        eps = (x - a * x0) / s
    else:
        eps = predict_eps(schedule, x, kk, out, target)
    ab, ab_prev = float(schedule.alpha_bar[k]), float(schedule.alpha_bar[k_prev])
    sigma = eta * math.sqrt((1 - ab_prev) / (1 - ab)) * math.sqrt(max(0.0, 1 - ab / ab_prev))
    x = math.sqrt(ab_prev) * x0 + math.sqrt(max(0.0, 1 - ab_prev - sigma ** 2)) * eps
    if sigma > 0:
        x = x + sigma * torch.randn(x.shape, generator=generator, dtype=x.dtype)
    return x


def ddim_sample(model, schedule, shape, generator, steps=50, eta=0.0, cond=None, target="eps",
                clip_x0=None, x_T=None, k_start=None, return_path=False):
    """DDIM over ddim_grid(T, steps, k_start), ending at k = 0. Start from x_T if given (for
    k_start < T, pass q_sample of an image at k_start: this is image-to-image)."""
    grid = ddim_grid(schedule.T, steps, k_start) + [0]
    with torch.no_grad():
        x = torch.randn(shape, generator=generator) if x_T is None else x_T
        path = [x]
        for k, k_prev in zip(grid[:-1], grid[1:], strict=True):
            x = ddim_step(model, schedule, x, k, k_prev, generator, cond, target, eta, clip_x0)
            path.append(x)
    return (x, path) if return_path else x


def ddim_invert(model, schedule, x0, steps=50, cond=None, target="eps", k_end=None,
                return_path=False):
    """Run deterministic DDIM backwards, from the data at k = 0 up to k_end (T by default),
    on the reverse of the sampling grid. The noise is evaluated at the current point."""
    if target == "x0":
        raise ValueError("inversion needs target 'eps' or 'v': an x0 model gives no noise at k=0")
    grid = [0] + ddim_grid(schedule.T, steps, k_end)[::-1]
    with torch.no_grad():
        x, path = x0, [x0]
        for k_prev, k in zip(grid[:-1], grid[1:], strict=True):
            kk = torch.full((len(x),), k_prev, dtype=torch.long)
            eps = predict_eps(schedule, x, kk, _call(model, x, k_prev, schedule.T, cond), target)
            ab_prev, ab = float(schedule.alpha_bar[k_prev]), float(schedule.alpha_bar[k])
            x0_hat = (x - math.sqrt(1 - ab_prev) * eps) / math.sqrt(ab_prev)
            x = math.sqrt(ab) * x0_hat + math.sqrt(1 - ab) * eps
            path.append(x)
    return (x, path) if return_path else x


class guided:
    """Classifier-free guidance: u + scale * (c - u), from a conditional and an unconditional
    call of the same model. Scale 1 is the conditional model, scale 0 the unconditional one.
    Rows without a condition (cond None) get the plain call."""

    def __init__(self, model, scale, null_cond=None):
        self.model, self.scale, self.null = model, scale, null_cond

    def null_cond(self, n):
        return self.model.null_cond(n)

    def __call__(self, x, t, cond=None):
        if cond is None:
            return self.model(x, t, None)
        null = self.model.null_cond(len(x)) if self.null is None else self.null
        c = self.model(x, t, cond)
        u = self.model(x, t, null)
        return u + self.scale * (c - u)


def prior_kl(schedule, x0):
    """KL(q(x_T | x0) || N(0, I)) per example, in nats: what the last step leaves unmodelled."""
    ab = float(schedule.alpha_bar[-1])
    s2 = 1.0 - ab
    per = 0.5 * (ab * x0.double() ** 2 + (s2 - 1.0 - math.log(s2)))  # float64: s2 is near 1
    return per.reshape(len(x0), -1).sum(dim=1)
