import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

EXAMPLES, BLOCK, WIDTH, MOMENTUM = 12_800, 32, 32, 0.9
RATES = (0.25, 0.5, 1.0, 1.41, 2.0, 2.83, 4.0)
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


print("batch  " + "  ".join(f"{rate:6.2f}" for rate in RATES) + "   best")
for batch in (32, 128, 512, 2048):
    losses = [train(batch, rate) for rate in RATES]
    best = min(range(len(RATES)), key=lambda i: losses[i] if losses[i] == losses[i] else float("inf"))
    print(f"{batch:5d}  " + "  ".join(f"{loss:6.3f}" for loss in losses) + f"   {RATES[best]:.2f}")
