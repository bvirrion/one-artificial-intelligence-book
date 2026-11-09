import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig

corpus = load_corpus("base")
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
torch.manual_seed(1)
model = GPT(G2)
x, y = batch(corpus.train, G2.block_size, 32, torch.Generator().manual_seed(0))  # one batch of 32 windows


def gradient(model):
    """Every parameter's gradient, flattened into one vector, then cleared."""
    g = torch.cat([p.grad.flatten() for p in model.parameters()])
    model.zero_grad()
    return g


F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
whole = gradient(model)
for k in range(8):  # eight micro-batches of 4 windows, each loss divided by 8
    xs, ys = x[4 * k:4 * k + 4], y[4 * k:4 * k + 4]
    (F.cross_entropy(model(xs).flatten(0, 1), ys.flatten()) / 8).backward()
accumulated = gradient(model)
diff = (whole - accumulated).abs().max().item()
print(f"{whole.numel():,} gradient entries; largest entry {whole.abs().max():.3e}")
print(f"one batch of 32 against eight micro-batches of 4: largest difference {diff:.2e}")
assert diff < 1e-6 * whole.abs().max(), "accumulation is not the big batch"
