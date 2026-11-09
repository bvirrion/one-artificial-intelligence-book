import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.gpt import GPT, CausalSelfAttention, GPTConfig, init_weights
from lab.trainer import evaluate, split, train, windows


class NoPosition(GPT):
    """The lab's GPT with its position embedding deleted."""

    def __init__(self, cfg):
        super().__init__(cfg)
        del self.position

    def features(self, ids):
        x = self.token(ids)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def sinusoids(T, d):
    """PE(p, 2i) = sin(p / 10000^(2i/d)) and PE(p, 2i + 1) = cos(p / 10000^(2i/d))."""
    angle = torch.arange(T)[:, None] / 10000 ** (torch.arange(0, d, 2) / d)
    table = torch.zeros(T, d)
    table[:, 0::2], table[:, 1::2] = angle.sin(), angle.cos()
    return table


class Sinusoid(NoPosition):
    """A fixed table of sinusoids in place of the learned embedding: a buffer, not a parameter."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.register_buffer("table", sinusoids(cfg.block_size, cfg.d), persistent=False)

    def features(self, ids):
        x = self.token(ids) + self.table[: ids.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def rotate(x, angles):
    """Turn each pair (x[..., 2i], x[..., 2i + 1]) by its angle. x: (B, h, T, d_h), angles: (T, d_h / 2)."""
    even, odd = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos(), angles.sin()
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


class RopeAttention(CausalSelfAttention):
    """Queries and keys turned by an angle that grows with their position; values too, if asked."""

    def __init__(self, cfg, values=False):
        super().__init__(cfg)
        self.values = values
        w = 10000 ** (-torch.arange(0, cfg.head_d, 2) / cfg.head_d)
        self.register_buffer("angles", torch.arange(cfg.block_size)[:, None] * w, persistent=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.split(self.query(x)), self.split(self.key(x)), self.split(self.value(x))
        q, k = rotate(q, self.angles[:T]), rotate(k, self.angles[:T])
        if self.values:
            v = rotate(v, self.angles[:T])
        scores = q @ k.transpose(-2, -1) / self.head_d**0.5
        scores = scores.masked_fill(self.future[:T, :T], float("-inf"))
        mixed = scores.softmax(dim=-1) @ v
        return self.out(mixed.transpose(1, 2).reshape(B, T, d))


class Rope(NoPosition):
    def __init__(self, cfg, values=False):
        super().__init__(cfg)
        for block in self.blocks:
            block.attention = RopeAttention(cfg, values)
            block.attention.apply(init_weights)


@torch.no_grad()
def shuffle_test(model, tokens):
    """Largest change of the last position's logits when the 31 tokens before it are shuffled."""
    _, val = split(tokens)
    x = val[:32][None]
    order = torch.randperm(31, generator=torch.Generator().manual_seed(0))
    shuffled = torch.cat([x[:, order], x[:, 31:]], dim=1)
    return (model(x)[0, -1] - model(shuffled)[0, -1]).abs().max().item()


def copy_loss(model, g, k=3, batch_size=32, vocab=16):
    """Random tokens; the target at position t is the token k places back."""
    x = torch.randint(vocab, (batch_size, 32), generator=g)
    logits = model(x)[:, k:]
    return F.cross_entropy(logits.reshape(-1, vocab), x[:, :-k].reshape(-1))


def copy_task(model, steps=1000, seed=1):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = copy_loss(model, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return copy_loss(model, torch.Generator().manual_seed(1234), batch_size=256).item()


@torch.no_grad()
def loss_by_position(model, tokens, T=64):
    """Mean loss at each position of 256 fixed validation windows of T tokens."""
    _, val = split(tokens)
    starts = torch.randint(len(val) - T - 1, (256,), generator=torch.Generator().manual_seed(1234))
    x, y = windows(val, starts, T)
    return F.cross_entropy(model(x).transpose(1, 2), y, reduction="none").mean(0)


def prose(model, tokens, seed):
    """Train on 32 tokens; return the loss on windows of 32, and on positions 32 to 63 of windows of 64."""
    train(model, tokens, seed=seed, quiet=True)
    return evaluate(model, split(tokens)[1], 32)[0], loss_by_position(model, tokens)[32:].mean().item()


tok, tokens = load_sample()
text, copy = GPTConfig(tok.vocab_size, 64, 2, 1, block_size=64), GPTConfig(16, 64, 2, 1, block_size=32)
schemes = {"none": NoPosition, "learned": GPT, "sinusoid": Sinusoid, "rope": Rope, "rope, v": lambda c: Rope(c, True)}
columns = ("prose 1", "prose 2", "past 1", "past 2", "copy 1", "copy 2")
print("seed:     " + " ".join(f"{c:>7}" for c in columns))
for name, kind in schemes.items():
    row = {}
    for seed in (1, 2):
        torch.manual_seed(seed)
        row[f"prose {seed}"], row[f"past {seed}"] = prose(kind(text), tokens, seed)
        torch.manual_seed(seed)
        row[f"copy {seed}"] = copy_task(kind(copy), seed=seed)
    print(f"{name:9} " + " ".join(f"{row[c]:7.3f}" for c in columns))
