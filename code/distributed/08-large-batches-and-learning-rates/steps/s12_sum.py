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


def train(batch, lr, seed=0, examples=EXAMPLES, scale=1):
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
        for p in model.parameters():  # what P ranks get from an all-reduce that sums: P times the mean
            p.grad.mul_(scale)
        opt.step()
    val = evaluate(model, val_data, BLOCK)[0]
    return val if val < 100 else float("nan")


for ranks in (1, 4, 16):
    batch = 32 * ranks
    summed, mean = train(batch, BASE, scale=ranks), train(batch, BASE)
    print(f"{ranks:2d} ranks of 32, rate {BASE}: gradients summed {summed:.3f}, averaged {mean:.3f}")
