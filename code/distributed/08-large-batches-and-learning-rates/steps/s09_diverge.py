import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

EXAMPLES, BLOCK, WIDTH, MOMENTUM = 12_800, 32, 32, 0.9
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def train(batch, lr, seed=0, examples=EXAMPLES, trace=None):
    """SGD with momentum on `examples` windows in batches of `batch`: the validation loss, or nan if it diverged."""
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
    g = torch.Generator().manual_seed(100 + seed)
    for _ in range(examples // batch):
        x, y = global_batch(train_data, g, 1, batch, BLOCK, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if trace is not None:
            trace.append(loss.item())
        if not loss.isfinite():
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    val = evaluate(model, val_data, BLOCK)[0]
    return val if val < 100 else float("nan")


for rate in (2.0, 2.83, 4.0, 5.66):
    trace = []
    val = train(128, rate, trace=trace)
    shown = "  ".join(f"{trace[i]:.2f}" if i < len(trace) else "  -" for i in (0, 9, 19, 39, 59, 99))
    print(f"rate {rate:4.2f}: training loss at steps 1, 10, 20, 40, 60, 100: {shown};  validation {val:.3f}")
