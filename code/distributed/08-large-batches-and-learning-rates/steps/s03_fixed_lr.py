import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

EXAMPLES, BLOCK, WIDTH, MOMENTUM, BASE = 12_800, 32, 32, 0.9, 0.25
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


print("batch  steps  validation loss: after 12,800 examples  after 25 steps")
for batch in (32, 128, 512, 2048):
    per_example, per_step = train(batch, BASE), train(batch, BASE, examples=25 * batch)
    print(f"{batch:5d}  {EXAMPLES // batch:5d}  {per_example:35.3f}  {per_step:14.3f}")
