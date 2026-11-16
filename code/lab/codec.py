"""A small neural audio codec (Book 13 ch. 18): a convolutional encoder from 16 kHz samples to
40 frames a second, residual vector quantisation with 4 codebooks of 64 codes, and a mirrored
decoder, trained on L1 plus chapter 10's multi-resolution STFT loss.

The training sound comes from a data file passed by path, which must define
`training_waves(n, seed) -> list of float32 arrays`; its text is part of the cache key.

codec(name, data) -> (Codec in eval mode, {log, seconds}); rvq_encode(model, wave) -> codes
(T, Q) int64; rvq_decode(model, codes, n_q) -> wave from the first n_q codebooks.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from lab.vocoder import stft_loss

STRIDES = (4, 4, 5, 5)  # 400 samples a frame: 40 frames a second at 16 kHz
HOP = int(np.prod(STRIDES))
DIM, CODEBOOKS, CODES = 32, 4, 64
CONFIGS = {
    "init": {"kmeans": True, "reset": True,
             "steps": 1500, "lr": 1e-3, "batch": 8, "crop": 8000},
    "plain": {"kmeans": False, "reset": False,
              "steps": 1500, "lr": 1e-3, "batch": 8, "crop": 8000},
}


class RVQ(nn.Module):
    """Residual vector quantisation: each codebook quantises what the previous ones left."""

    def __init__(self, q=CODEBOOKS, k=CODES, d=DIM):
        super().__init__()
        self.books = nn.Parameter(torch.randn(q, k, d))

    def forward(self, z, n_q=None):
        """z (B, T, D) -> (quantised, with a straight-through gradient; codes (B, T, n_q);
        codebook and commitment loss)."""
        residual, out, codes, loss = z, torch.zeros_like(z), [], 0.0
        for book in self.books[: n_q or len(self.books)]:
            idx = torch.cdist(residual.detach(), book[None].expand(len(z), -1, -1)).argmin(-1)
            chosen = book[idx]
            loss = loss + F.mse_loss(chosen, residual.detach())
            loss = loss + 0.25 * F.mse_loss(residual, chosen.detach())
            out = out + chosen
            residual = residual - chosen.detach()
            codes.append(idx)
        return z + (out - z).detach(), torch.stack(codes, -1), loss


def _convs(channels, strides, transpose):
    layers, conv = [], nn.ConvTranspose1d if transpose else nn.Conv1d
    for (a, b), s in zip(channels, strides, strict=True):
        pad = s // 2 + s % 2
        extra = {"output_padding": s % 2} if transpose else {}
        layers += [nn.ELU(), conv(a, b, 2 * s, stride=s, padding=pad, **extra)]
    return layers


class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        ch = (16, 24, 32, 48, 64)
        self.encoder = nn.Sequential(nn.Conv1d(1, ch[0], 7, padding=3),
                                     *_convs(zip(ch, ch[1:], strict=False), STRIDES, False),
                                     nn.ELU(), nn.Conv1d(ch[-1], DIM, 3, padding=1))
        back = ch[::-1]
        self.decoder = nn.Sequential(nn.Conv1d(DIM, back[0], 3, padding=1),
                                     *_convs(zip(back, back[1:], strict=False), STRIDES[::-1],
                                             True),
                                     nn.ELU(), nn.Conv1d(back[-1], 1, 7, padding=3))
        self.rvq = RVQ()

    def forward(self, wave, n_q=None):
        """(B, N) with N a multiple of HOP -> (rebuilt (B, N), codes, quantiser loss)."""
        z = self.encoder(wave[:, None]).transpose(1, 2)
        q, codes, loss = self.rvq(z, n_q)
        return self.decoder(q.transpose(1, 2))[:, 0, : wave.shape[1]], codes, loss


def rvq_encode(model, wave):
    """Codes (T, Q) of one wave, padded to whole frames."""
    x = torch.tensor(np.pad(wave, (0, -len(wave) % HOP)), dtype=torch.float32)[None]
    with torch.no_grad():
        return model(x)[1][0]


def rvq_decode(model, codes, n_q=None):
    """The wave from codes (T, Q), using the first n_q codebooks."""
    n_q = n_q or codes.shape[1]
    with torch.no_grad():
        q = sum(model.rvq.books[i][codes[:, i]] for i in range(n_q))
        return model.decoder(q.T[None])[0, 0].numpy()


def _load_data(path):
    spec = importlib.util.spec_from_file_location("codec_data", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(module)
    return module


def _kmeans(x, k, g, iters=10):
    centres = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(iters):
        idx = torch.cdist(x, centres).argmin(1)
        for j in range(k):
            if (idx == j).any():
                centres[j] = x[idx == j].mean(0)
    return centres


def train_codec(cfg, waves, seed=0, log_every=200):
    """Random crops of the waves; quantiser dropout (1 to 4 codebooks per batch); with kmeans,
    each codebook starts from k-means of its residuals on the first batch; with reset, codes
    unused for 200 steps restart at a random residual. Logs loss and codes in use."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model, start, log = Codec(), time.time(), []
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    used = torch.zeros(CODEBOOKS, CODES)

    def batch():
        out = []
        for i in torch.randint(len(waves), (cfg["batch"],), generator=g).tolist():
            w = waves[i]
            a = int(torch.randint(len(w) - cfg["crop"], (1,), generator=g))
            out.append(torch.tensor(w[a : a + cfg["crop"]]))
        return torch.stack(out)

    if cfg["kmeans"]:
        with torch.no_grad():
            residual = model.encoder(batch()[:, None]).transpose(1, 2).reshape(-1, DIM)
            for book in model.rvq.books:
                book.copy_(_kmeans(residual, CODES, g))
                residual = residual - book[torch.cdist(residual, book).argmin(1)]
    for step in range(1, cfg["steps"] + 1):
        x = batch()
        n_q = int(torch.randint(1, CODEBOOKS + 1, (1,), generator=g))
        y, codes, q_loss = model(x, n_q)
        loss = F.l1_loss(y, x) + stft_loss(y, x) + q_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        for i in range(n_q):
            used[i] += torch.bincount(codes[..., i].flatten(), minlength=CODES)
        if cfg["reset"] and step % 200 == 0:
            with torch.no_grad():
                z = model.encoder(x[:, None]).transpose(1, 2).reshape(-1, DIM)
                for i, book in enumerate(model.rvq.books):
                    dead = (used[i] == 0).nonzero().flatten()
                    book[dead] = z[torch.randint(len(z), (len(dead),), generator=g)]
                    z = z - book[torch.cdist(z, book).argmin(1)]
        if step % log_every == 0:
            log.append((step, float(loss.detach()), [int((u > 0).sum()) for u in used]))
            used.zero_()
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


def _stem(name, data):
    here = Path(__file__).resolve()
    parts = (here, here.parent / "vocoder.py", Path(data), CONFIGS[name])
    return f"codec-{name}-" + fingerprint(*parts)


def codec(name, data):
    """(Codec in eval mode, {log, seconds}) for a name of CONFIGS and a data file, trained
    once."""
    stem = _stem(name, data)
    command = [sys.executable, "-m", "lab.codec", name, str(Path(data).resolve())]
    cache = cached_run(stem, command, (".pt",))
    run = torch.load(cache / f"{stem}.pt", weights_only=True)
    model = Codec()
    model.load_state_dict(run["state"])
    return model.eval(), {"log": run["log"], "seconds": run["seconds"]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    name, data = sys.argv[1], sys.argv[2]
    result = train_codec(CONFIGS[name], _load_data(data).training_waves(400, 0))
    atomic_save(result, cache_dir() / f"{_stem(name, data)}.pt")
    print(json.dumps({"name": name, "seconds": result["seconds"], "last": result["log"][-1]}))
