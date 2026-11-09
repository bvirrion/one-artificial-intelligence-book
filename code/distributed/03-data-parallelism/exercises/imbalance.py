"""Weekend problem, part III: the plain mean of slice means against the weighted mean, over many global batches."""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.model import TinyGPT
from lab.trainer import split, windows

BATCH, BLOCK, WIDTH, SLICES, TRIALS, REFERENCE = 32, 32, 32, (20, 4, 4, 4), 200, 4096
tok, tokens = load_sample()
train_data, _ = split(tokens)
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
g = torch.Generator().manual_seed(3)


def gradient(x, y):
    model.zero_grad()
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def draw(n):
    return windows(train_data, torch.randint(len(train_data) - BLOCK - 1, (n,), generator=g), BLOCK)


truth = torch.stack([gradient(*draw(256)) for _ in range(REFERENCE // 256)]).mean(0)  # the expected gradient, nearly
errors = {"plain": [], "weighted": []}
for _ in range(TRIALS):
    x, y = draw(BATCH)
    parts = [gradient(xs, ys) for xs, ys in zip(x.split(SLICES), y.split(SLICES), strict=True)]
    plain = torch.stack(parts).mean(0)
    weighted = sum(n / BATCH * p for n, p in zip(SLICES, parts, strict=True))
    errors["plain"].append(((plain - truth) ** 2).sum().item())
    errors["weighted"].append(((weighted - truth) ** 2).sum().item())
mse = {k: sum(v) / TRIALS for k, v in errors.items()}
factor = BATCH / len(SLICES) ** 2 * sum(1 / n for n in SLICES)
print(f"{TRIALS} global batches of {BATCH} windows, slices {list(SLICES)}, expected gradient from {REFERENCE} windows")
print(f"mean squared error: plain {mse['plain']:.3e}, weighted {mse['weighted']:.3e}")
print(f"ratio {mse['plain'] / mse['weighted']:.2f}")
print(f"penalty factor N / P^2 * sum(1 / n_i) = {factor:.2f}")
