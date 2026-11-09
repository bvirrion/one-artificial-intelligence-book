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
def random_windows_loss(model, data, seed, n=256, block_size=32):
    """The loss on n windows drawn at random: a new draw, a new number."""
    x, y = windows(data, torch.randint(len(data) - block_size - 1, (n,), generator=torch.Generator().manual_seed(seed)),
                   block_size)
    return F.cross_entropy(model(x).reshape(-1, model.cfg.vocab_size), y.reshape(-1)).item()


@torch.no_grad()
def all_windows_loss(model, data, block_size=32):
    """The loss on every token of data, in windows that do not overlap."""
    x, y = windows(data, torch.arange(0, len(data) - block_size - 1, block_size), block_size)
    return F.cross_entropy(model(x).reshape(-1, model.cfg.vocab_size), y.reshape(-1)).item()


tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32)
torch.manual_seed(1)
model = GPT(cfg)
train_loop(model, tokens, log_every=3000)
_, val_data = split(tokens)
draws = [random_windows_loss(model, val_data, seed) for seed in range(5)]
print("five draws of 256 random windows:", " ".join(f"{v:.3f}" for v in draws))
print(f"spread {max(draws) - min(draws):.3f}")
print("the fixed windows of evaluate, twice:", " ".join(f"{evaluate(model, val_data, 32)[0]:.3f}" for _ in range(2)))
print(f"every window of validation: {all_windows_loss(model, val_data):.3f}")
