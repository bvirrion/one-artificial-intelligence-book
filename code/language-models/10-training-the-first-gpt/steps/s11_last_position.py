import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import evaluate, split, windows


def train_loop(model, tokens, steps=3000, batch_size=32, block_size=32, lr=3e-3, seed=1, log_every=1000):
    """The loop of lab.trainer.train, without its records."""
    train_data, val_data = split(tokens)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps + 1):
        starts = torch.randint(len(train_data) - block_size - 1, (batch_size,), generator=g)
        x, y = windows(train_data, starts, block_size)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if log_every and step % log_every == 0:
            every, last = evaluate(model, val_data, block_size)
            print(f"step {step:5d}  train {loss.item():5.2f}  val {every:5.2f}  val, last position {last:5.2f}")
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def losses_by_position(model, data, block_size=32):
    """The loss of every target in every window of data: a row per window, a column per position."""
    x, y = windows(data, torch.arange(0, len(data) - block_size - 1, block_size), block_size)
    return F.cross_entropy(model(x).transpose(1, 2), y, reduction="none")


tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32)
torch.manual_seed(1)
model = GPT(cfg)
train_loop(model, tokens, log_every=3000)
losses = losses_by_position(model, split(tokens)[1])
loss = losses.mean(0)
print("positions   " + " ".join(f"{f'{p}-{p + 3}':>5}" for p in range(0, 32, 4)))
print("loss        " + " ".join(f"{v:5.2f}" for v in loss.view(8, 4).mean(1).tolist()))
print(f"position 0: {loss[0]:.2f}, position 31: {loss[31]:.2f}, mean {loss.mean():.3f}")
print(f"{len(losses)} windows; at one position, 256 windows give a standard error of {losses[:, 31].std() / 16:.3f}")
