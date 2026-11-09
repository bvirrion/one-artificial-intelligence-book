import torch
from lab.data import load_sample
from lab.trainer import evaluate, split, train
from torch import nn


class Attention(nn.Module):
    def __init__(self, d, heads, out):
        super().__init__()
        self.qkv = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(3))
        self.out = nn.Linear(d, d, bias=False) if out else nn.Identity()
        self.heads, self.head_d = heads, d // heads
        self.register_buffer("future", torch.triu(torch.ones(32, 32, dtype=torch.bool), diagonal=1))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = (f(x).view(B, T, self.heads, self.head_d).transpose(1, 2) for f in self.qkv)
        scores = (q @ k.transpose(-2, -1) / self.head_d**0.5).masked_fill(self.future[:T, :T], float("-inf"))
        return self.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, d))


class Model(nn.Module):
    """Every row of the chapter's table: residual, ff (None, plain, residual), heads, out, norm (None, post, pre), N."""

    def __init__(self, residual, ff, heads, out, norm, layers, d=64):
        super().__init__()
        self.cfg = residual, ff, norm
        self.token, self.position = nn.Embedding(512, d), nn.Embedding(32, d)
        self.att = nn.ModuleList(Attention(d, heads, out) for _ in range(layers))
        mlp = (lambda: nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))) if ff else nn.Identity
        self.ff = nn.ModuleList(mlp() for _ in range(layers))
        unit = (lambda: nn.LayerNorm(d)) if norm else nn.Identity
        self.n1, self.n2 = (nn.ModuleList(unit() for _ in range(layers)) for _ in range(2))
        self.norm = nn.LayerNorm(d) if norm == "pre" else nn.Identity()
        self.head = nn.Linear(d, 512)

    def forward(self, ids):
        residual, ff, norm = self.cfg
        x = self.token(ids) + self.position(torch.arange(ids.shape[1]))
        for att, mlp, n1, n2 in zip(self.att, self.ff, self.n1, self.n2, strict=True):
            a = att(n1(x) if norm == "pre" else x)
            x = n1(x + a) if norm == "post" else x + a if residual else a
            if ff:
                m = mlp(n2(x) if norm == "pre" else x)
                x = n2(x + m) if norm == "post" else x + m if ff == "residual" else m
        return self.head(self.norm(x))


ROWS = {
    "one head": (False, None, 1, False, None, 1),
    "+ residual": (True, None, 1, False, None, 1),
    "+ feed-forward": (True, "plain", 1, False, None, 1),
    "+ its residual": (True, "residual", 1, False, None, 1),
    "+ 2 heads": (True, "residual", 2, True, None, 1),
    "+ post-norm": (True, "residual", 2, True, "post", 1),
    "pre-norm instead": (True, "residual", 2, True, "pre", 1),
    "N = 2": (True, "residual", 2, True, "pre", 2),
    "N = 4": (True, "residual", 2, True, "pre", 4),
}
tok, tokens = load_sample()
_, val = split(tokens)
print("row               parameters  val, seed 2")
for name, cfg in ROWS.items():
    torch.manual_seed(2)
    model = Model(*cfg)
    train(model, tokens, seed=2, quiet=True)
    with torch.no_grad():
        loss = evaluate(model, val, 32)[0]
    print(f"{name:17} {sum(p.numel() for p in model.parameters()):10d} {loss:12.2f}")
