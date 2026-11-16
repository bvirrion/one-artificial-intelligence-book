import torch
from s01_matrix import MASK, K, absorbing, uniform


def kept(betas):
    """alpha_bar_t: the probability that a token has never been hit in t steps."""
    return torch.cumprod(1 - torch.tensor(betas, dtype=torch.float64), 0)


def uniform_bar(a):
    return a * torch.eye(K, dtype=torch.float64) + (1 - a) / K


def absorbing_bar(a):
    q = a * torch.eye(K + 1, dtype=torch.float64)
    q[:, MASK] += 1 - a
    return q


if __name__ == "__main__":
    betas = [1 / (40 - s) for s in range(40)]  # chosen so that alpha_bar_t = 1 - t / 40
    a = kept(betas)
    print("alpha_bar at t = 10, 20, 40:", [round(float(a[t - 1]), 4) for t in (10, 20, 40)])
    for name, step, bar in (("uniform", uniform, uniform_bar),
                            ("absorbing", absorbing, absorbing_bar)):
        product = torch.eye(len(step(0.0)), dtype=torch.float64)
        worst = 0.0
        for t, beta in enumerate(betas):
            product = product @ step(beta)
            worst = max(worst, float((product - bar(a[t])).abs().max()))
        print(f"{name}: product of t matrices against the closed form, worst gap {worst:.1e}")
