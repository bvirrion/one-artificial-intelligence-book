import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

EXAMPLES, BLOCK, WIDTH, MOMENTUM, BASE = 12_800, 32, 32, 0.9, 0.25
RULES = {"fixed": lambda b: BASE, "square root": lambda b: BASE * (b / 32) ** 0.5, "linear": lambda b: BASE * b / 32}
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def train(batch, lr, seed=0, examples=EXAMPLES):
    """SGD with momentum on `examples` windows in batches of `batch`: the validation loss, or nan if it diverged."""
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
    g = torch.Generator().manual_seed(100 + seed)
    for _ in range(examples // batch):
        x, y = global_batch(train_data, g, 1, batch, BLOCK, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not loss.isfinite():
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    val = evaluate(model, val_data, BLOCK)[0]
    return val if val < 100 else float("nan")


SEEDS = (0, 1, 2)
print("batch  " + "  ".join(f"{name:>17s}" for name in RULES) + "   (mean and standard error over 3 seeds)")
for batch in (32, 128, 512):
    cells = []
    for rule in RULES.values():
        losses = torch.tensor([train(batch, rule(batch), seed) for seed in SEEDS])
        cells.append(f"{losses.mean():.3f} +- {losses.std() / len(SEEDS) ** 0.5:.3f}")
    print(f"{batch:5d}  " + "  ".join(f"{cell:>17s}" for cell in cells))
