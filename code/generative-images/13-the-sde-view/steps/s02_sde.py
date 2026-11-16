import math

import torch


def euler_maruyama(f, g, x, t0, t1, n, gen, keep=()):
    """dx = f(x, t) dt + g(t) dW from t0 to t1 in n steps of dt = (t1 - t0) / n. A step adds
    f dt and g sqrt(|dt|) z; dt < 0 runs backwards in time. Returns x(t1), {step: x}."""
    dt, seen = (t1 - t0) / n, {}
    for i in range(n):
        t = t0 + i * dt
        z = torch.randn(x.shape, generator=gen, dtype=x.dtype)
        x = x + f(x, t) * dt + g(t) * math.sqrt(abs(dt)) * z
        if i + 1 in keep:
            seen[i + 1] = x
    return x, seen


def ou_drift(x, t):  # the Ornstein-Uhlenbeck process dx = -x dt + sqrt(2) dW
    return -x


def ou_diffusion(t):
    return math.sqrt(2)


if __name__ == "__main__":
    gen = torch.Generator().manual_seed(0)
    x0 = torch.full((100000,), 2.0, dtype=torch.float64)
    _, seen = euler_maruyama(ou_drift, ou_diffusion, x0, 0.0, 2.0, 400, gen,
                             keep=(100, 200, 400))
    for step, x in seen.items():
        t = step * 2.0 / 400
        print(f"t = {t:.1f}: mean {float(x.mean()):.4f} (exact {2 * math.exp(-t):.4f}),"
              f" variance {float(x.var()):.4f} (exact {1 - math.exp(-2 * t):.4f})")
