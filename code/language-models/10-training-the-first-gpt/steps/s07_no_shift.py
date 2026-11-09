import torch
import torch.nn.functional as F
from lab.checks import assert_causal
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import evaluate, sample, split


def windows(data, starts, block_size):
    """The bug: each target is the input itself, not the next token."""
    x = torch.stack([data[s : s + block_size] for s in starts.tolist()])
    y = torch.stack([data[s : s + block_size] for s in starts.tolist()])
    return x, y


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


tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32)
torch.manual_seed(1)
model = GPT(cfg)
train_loop(model, tokens, steps=100, log_every=50)
assert_causal(model, tok.vocab_size)
print("causal: yes")
print(ascii(sample(model, tok, "The ocean", n=20)))
