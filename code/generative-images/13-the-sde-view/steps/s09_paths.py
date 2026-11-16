import torch
from s02_sde import euler_maruyama
from s05_vp_ve import vp_diffusion
from s06_reverse import reverse_drift
from s08_pf_ode import no_noise, ode_drift

if __name__ == "__main__":
    x1 = torch.linspace(-3, 3, 2001, dtype=torch.float64)  # starts in increasing order
    q = float(torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(0.7)))
    samplers = (("SDE", reverse_drift, vp_diffusion), ("ODE", ode_drift, no_noise))
    for name, drift, g in samplers:
        x, _ = euler_maruyama(drift, g, x1, 1.0, 0.0, 1000, torch.Generator().manual_seed(2))
        left, below = x < 0.25, x1 < q
        swaps = int((x.diff() < 0).sum())
        print(f"{name}: neighbours out of order at t = 0: {swaps} of 2000;"
              f" largest start ending left {float(x1[left].max()):+.3f}")
        right_low, left_high = (~left[below]).double().mean(), left[~below].double().mean()
        print(f"     starts below {q:.3f} ending right {float(right_low):.3f},"
              f" above it ending left {float(left_high):.3f}")
