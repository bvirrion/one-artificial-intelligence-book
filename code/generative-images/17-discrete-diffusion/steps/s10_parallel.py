import torch
from s03_digits import sample

WORDS, MASK = ["New", "York", "Los", "Angeles"], 4


def exact(z):
    """The exact denoiser of two-word names, New York or Los Angeles, half the time each: a
    revealed word decides the other; with none revealed, each is a coin."""
    new = ((z == 0) | (z == 1)).any(1).double()
    los = ((z == 2) | (z == 3)).any(1).double()
    a = torch.where(new + los > 0, new, torch.full_like(new, 0.5))
    p = torch.zeros(len(z), 2, 5, dtype=torch.float64)
    p[:, 0, 0], p[:, 0, 2], p[:, 1, 1], p[:, 1, 3] = a, 1 - a, a, 1 - a
    return p.clamp(min=1e-30).log()


if __name__ == "__main__":
    for steps in (1, 2, 4, 16):
        x = sample(exact, 10000, steps, torch.Generator().manual_seed(6), MASK, 2)
        names = [f"{WORDS[a]} {WORDS[b]}" for a, b in x.tolist()]
        shares = {n: names.count(n) / len(names) for n in sorted(set(names))}
        print(f"{steps:2d} steps:", ", ".join(f"{n} {v:.3f}" for n, v in shares.items()))
