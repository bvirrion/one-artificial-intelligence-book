import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.gpt import GPTConfig
from s02_closed_form import uniform_bar
from s03_digits import TEST, TRAIN, bidirectional, fit
from s04_bound import bound_bits

T, K = 16, 17  # 16 steps; alpha_bar_t = 1 - t / T, so x_T is uniform noise
A = [1 - t / T for t in range(T + 1)]
BAR = torch.stack([uniform_bar(torch.tensor(a)) for a in A]).float()  # q(x_t | x_0)
STEP = torch.stack([BAR[0]] + [uniform_bar(torch.tensor(A[t] / A[t - 1]))
                               for t in range(1, T + 1)]).float()  # q(x_t | x_{t-1})


def reverse(model, xt, t, x0=None):
    """q(x_{t-1} | x_t, x0) for the true x0 if given, else p(x_{t-1} | x_t): the same formula
    with the model's p(x0 | x_t) in place of x0. The time is a first token, K + t - 1."""
    p0 = F.one_hot(x0, K).float() if x0 is not None else \
        model(torch.cat([(K + t - 1)[:, None], xt], 1))[:, 1:, :K].softmax(-1)
    onehot = F.one_hot(xt, K).float()
    col = onehot @ STEP[t].transpose(1, 2)  # q(x_t | x_{t-1} = j) for every j
    denom = onehot @ BAR[t].transpose(1, 2)  # q(x_t | x0 = i) for every i
    return col * ((p0 / denom) @ BAR[t - 1])


def uniform_loss(model, x0, g):
    """T times the KL between the true and the model's reverse step at a random t, per pixel:
    an unbiased estimate of the bound in nats per pixel (the prior term is 0)."""
    t = torch.randint(1, T + 1, (len(x0),), generator=g)
    probs = F.one_hot(x0, K).float() @ BAR[t]
    xt = torch.multinomial(probs.flatten(0, 1), 1, generator=g).view(x0.shape)
    q, p = reverse(None, xt, t, x0), reverse(model, xt, t)
    return T * (torch.xlogy(q, q) - q * p.clamp(min=1e-30).log()).sum(-1).mean()


def uniform_model():
    model = bidirectional(GPTConfig(K + T, 64, 4, 2, 65))
    return fit("uniform", Path(__file__), model, uniform_loss,
               lambda g: TRAIN[torch.randint(len(TRAIN), (64,), generator=g)], 3000)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    uniform_model()
elif __name__ == "__main__":
    model, _ = uniform_model()
    mean, se = bound_bits(model, TEST, torch.Generator().manual_seed(2), loss=uniform_loss)
    print(f"uniform noise, test digits: bound {mean:.3f} +- {se:.3f} bits per pixel")
    g = torch.Generator().manual_seed(1)
    x = torch.randint(K, (3, 64), generator=g)
    with torch.no_grad():
        for t in range(T, 0, -1):
            p = reverse(model, x, torch.full((3,), t))
            x = torch.multinomial(p.flatten(0, 1), 1, generator=g).view(x.shape)
    for row in x.view(3, 8, 8).transpose(0, 1):
        print("   ".join("".join(".,:;=+*#%@"[int(v) * 10 // 17] for v in r) for r in row))
