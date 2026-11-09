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


def train(batch, lr, seed=0, examples=EXAMPLES, warmup=0.0):
    """SGD with momentum on `examples` windows in batches of `batch`: the validation loss, or nan if it diverged."""
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
    g = torch.Generator().manual_seed(100 + seed)
    steps = examples // batch
    for step in range(steps):
        if warmup:  # from BASE up to lr, linearly, over the first `warmup` share of the steps
            opt.param_groups[0]["lr"] = BASE + (lr - BASE) * min(1.0, step / (warmup * steps))
        x, y = global_batch(train_data, g, 1, batch, BLOCK, 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not loss.isfinite():
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    val = evaluate(model, val_data, BLOCK)[0]
    return val if val < 100 else float("nan")


print("batch  steps  linear  linear, warmup over the first quarter   (validation loss)")
for batch in (128, 512, 2048):
    plain, warm = train(batch, RULES["linear"](batch)), train(batch, RULES["linear"](batch), warmup=0.25)
    print(f"{batch:5d}  {EXAMPLES // batch:5d}  {plain:6.3f}  {warm:6.3f}")
