"""Exercise 8: post-norm and pre-norm at N = 4, peak rate 0.01, cosine decay, with and without 200 warm-up steps."""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.schedules import warmup_cosine
from lab.trainer import evaluate, split, windows


def forward_post(block, x):
    x = block.norm1(x + block.attention(x))
    return block.norm2(x + block.feed_forward(x))


def run(post, warmup, steps=1000, lr=1e-2):
    torch.manual_seed(1)
    model = GPT(GPTConfig(512, d=64, heads=2, layers=4, block_size=32))
    if post:
        for block in model.blocks:
            block.forward = forward_post.__get__(block)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(1)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, steps, warmup, lr)
        x, y = windows(train_data, torch.randint(len(train_data) - 33, (32,), generator=g), 32)
        loss = F.cross_entropy(model(x).reshape(-1, 512), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return evaluate(model, val_data, 32)[0]


tok, tokens = load_sample()
train_data, val_data = split(tokens)
for post in (True, False):
    for warmup in (0, 200):
        name = "post-norm" if post else "pre-norm"
        print(f"{name + ',':10} warm-up {warmup:3d}: val {run(post, warmup):.2f}")
