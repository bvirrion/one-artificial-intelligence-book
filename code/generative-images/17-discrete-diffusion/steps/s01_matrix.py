import torch

K, MASK = 17, 17  # grey levels 0..16; the absorbing state is an 18th, the mask


def uniform(beta):
    """Stay with probability 1 - beta, else jump to any of the K levels."""
    return (1 - beta) * torch.eye(K, dtype=torch.float64) + beta / K


def absorbing(beta):
    """Stay with probability 1 - beta, else become the mask, which never leaves."""
    q = (1 - beta) * torch.eye(K + 1, dtype=torch.float64)
    q[:, MASK] += beta
    return q


def leaky(beta):  # the staged slip: the mask column forgotten, so rows sum to 1 - beta
    return (1 - beta) * torch.eye(K + 1, dtype=torch.float64)


if __name__ == "__main__":
    for name, q in (("uniform", uniform(0.05)), ("absorbing", absorbing(0.05)),
                    ("leaky", leaky(0.05))):
        p = torch.zeros(len(q), dtype=torch.float64)
        p[8] = 1.0  # a pixel of grey level 8
        print(f"{name}: rows sum to {q.sum(1).min():.2f} .. {q.sum(1).max():.2f}")
        for t in range(61):
            if t in (5, 20, 60):
                last = f", mask {p[MASK]:.3f}" if len(p) > K else ""
                print(f"  t = {t:2d}: P(level 8) {p[8]:.3f}, P(level 0) {p[0]:.3f}{last},"
                      f" total {p.sum():.3f}")
            p = p @ q
