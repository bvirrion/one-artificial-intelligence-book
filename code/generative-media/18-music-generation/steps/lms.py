"""Chapter 18's language models, each a cached run: a GPT on note events (learned absolute
positions or rotary), the same on 20 tunes only, and GPTs on codec tokens of the same tunes
rendered to sound, the four codebooks predicted together with MusicGen's delay pattern."""

import json
import sys
import time
from pathlib import Path

import music
import torch
import torch.nn.functional as F
from lab import codec as codec_lib
from lab.gpt import GPT, Block, GPTConfig
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

HERE = Path(__file__).resolve()
DATA = HERE.parent / "music.py"
CONFIGS = {
    "events": {"kind": "events", "tunes": 4000, "d": 64, "layers": 4, "block": 128,
               "steps": 5000},
    "rotary": {"kind": "events", "tunes": 4000, "d": 64, "layers": 4, "block": 128,
               "steps": 5000, "rotary": True},
    "few": {"kind": "events", "tunes": 20, "d": 64, "layers": 4, "block": 128, "steps": 1500},
    "audio": {"kind": "audio", "tunes": 2000, "d": 64, "layers": 4, "steps": 1500},
    "audio_big": {"kind": "audio", "tunes": 2000, "d": 128, "layers": 4, "steps": 1500},
}
Q, K = codec_lib.CODEBOOKS, codec_lib.CODES
PAD = K  # the empty slot of the delay pattern, and the start of every codebook


def rotate(x, base=10000.0):
    """Rotary position embedding of (B, h, T, d_h): pairs of channels turned by angles that
    grow with the position, so that a dot product depends on the positions' difference only."""
    T, d = x.shape[-2], x.shape[-1]
    freq = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
    angle = torch.arange(T, dtype=torch.float32)[:, None] * freq
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class RotaryGPT(GPT):
    """lab.gpt's GPT with rotary queries and keys and no position table: any length runs."""

    def features(self, ids):
        x = self.token(ids)
        for block in self.blocks:
            att = block.attention
            h = block.norm1(x)
            q, k, v = (att.split(f(h)) for f in (att.query, att.key, att.value))
            q, k = rotate(q), rotate(k)
            future = torch.triu(torch.ones(ids.shape[1], ids.shape[1], dtype=torch.bool), 1)
            s = (q @ k.transpose(-2, -1) / att.head_d**0.5).masked_fill(future, float("-inf"))
            x = x + att.out((s.softmax(-1) @ v).transpose(1, 2).reshape(x.shape))
            x = x + block.feed_forward(block.norm2(x))
        return self.norm(x)


def delay(codes):
    """(T, Q) codes -> (T + Q, Q) with codebook q shifted q + 1 steps late, PAD elsewhere:
    at each step the model predicts codebook 0 of frame t, codebook 1 of frame t - 1, ..."""
    T = codes.shape[0]
    out = torch.full((T + Q, Q), PAD, dtype=torch.long)
    for q in range(Q):
        out[q + 1 : q + 1 + T, q] = codes[:, q]
    return out


def undelay(steps):
    """The inverse of delay: (T + Q, Q) -> (T, Q)."""
    T = steps.shape[0] - Q
    return torch.stack([steps[q + 1 : q + 1 + T, q] for q in range(Q)], 1)


class AudioLM(nn.Module):
    """A GPT over steps of the delay pattern: the Q tokens of a step are embedded and summed,
    and Q heads predict the next step's Q tokens at once."""

    def __init__(self, d, layers, block):
        super().__init__()
        self.cfg = GPTConfig(vocab_size=K + 1, d=d, heads=4, layers=layers, block_size=block)
        self.token = nn.ModuleList(nn.Embedding(K + 1, d) for _ in range(Q))
        self.position = nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(self.cfg) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList(nn.Linear(d, K, bias=False) for _ in range(Q))

    def forward(self, steps):
        """(B, S, Q) -> logits (B, S, Q, K)."""
        x = sum(e(steps[..., q]) for q, e in enumerate(self.token))
        x = x + self.position(torch.arange(steps.shape[1]))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return torch.stack([h(x) for h in self.heads], 2)


def event_data(n):
    """All n tunes' events back to back: one long sequence to cut windows from."""
    return torch.tensor([t for i in range(n) for t in music.events(music.tune(i)[1])])


def audio_data(n):
    """The delay-pattern steps of n rendered tunes, through the "init" codec."""
    model = codec_lib.codec("init", DATA)[0]
    waves = (music.render(music.tune(i)[1]) for i in range(n))
    return [delay(codec_lib.rvq_encode(model, w)) for w in waves]


def train(cfg, seed=0, batch=16, lr=3e-3):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    if cfg["kind"] == "events":
        data = event_data(cfg["tunes"])
        gpt = RotaryGPT if cfg.get("rotary") else GPT
        model = gpt(GPTConfig(music.VOCAB, cfg["d"], 4, cfg["layers"], cfg["block"]))
    else:
        data = audio_data(cfg["tunes"])
        model = AudioLM(cfg["d"], cfg["layers"], max(len(s) for s in data))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    log, start = [], time.time()
    for step in range(1, cfg["steps"] + 1):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, step / 100) * (1 - 0.9 * step / cfg["steps"])
        if cfg["kind"] == "events":
            at = torch.randint(len(data) - cfg["block"] - 1, (batch,), generator=g)
            x = torch.stack([data[a : a + cfg["block"] + 1] for a in at.tolist()])
            loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        else:
            x = torch.stack([data[i] for i in torch.randint(len(data), (batch,), generator=g)])
            target = x[:, 1:]
            logits = model(x[:, :-1]).flatten(0, 2)
            loss = F.cross_entropy(logits, target.flatten(), ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            log.append((step, float(loss.detach())))
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start,
            "params": sum(p.numel() for p in model.parameters())}


def _stem(name):
    root = HERE.parents[3] / "lab"
    parts = [HERE, DATA, root / "gpt.py"]
    if CONFIGS[name]["kind"] == "audio":
        parts += [root / "codec.py", root / "vocoder.py"]
    return f"music-{name}-" + fingerprint(*parts, CONFIGS[name])


def lm(name):
    """(model in eval mode, {log, seconds, params}) for a name of CONFIGS, trained once."""
    stem = _stem(name)
    cache = cached_run(stem, [sys.executable, str(HERE), name], (".pt",))
    run = torch.load(cache / f"{stem}.pt", weights_only=True)
    cfg = CONFIGS[name]
    if cfg["kind"] == "events":
        gpt = RotaryGPT if cfg.get("rotary") else GPT
        model = gpt(GPTConfig(music.VOCAB, cfg["d"], 4, cfg["layers"], cfg["block"]))
    else:
        model = AudioLM(cfg["d"], cfg["layers"], run["state"]["position.weight"].shape[0])
    model.load_state_dict(run["state"])
    return model.eval(), {k: run[k] for k in ("log", "seconds", "params")}


if __name__ == "__main__":
    torch.set_num_threads(1)
    name = sys.argv[1]
    result = train(CONFIGS[name])
    atomic_save(result, cache_dir() / f"{_stem(name)}.pt")
    print(json.dumps({"name": name, "seconds": result["seconds"], "last": result["log"][-1]}))
