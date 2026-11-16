"""The model: a video autoencoder, and a denoiser in its latent that reads the caption."""
import time

import torch
from lab.denoisers import Context, DiT
from lab.flowmatch import fm_loss
from lab.spacetime import VideoVAE
from s02_data import SEEN, WORDS, ids
from torch import nn


def autoencoder():
    """Clips (B, 16, 3, 32, 32) in [-1, 1] -> latents (B, 8, 4, 8, 8): 24 times fewer."""
    return VideoVAE(width=8, time_halvings=1, space_halvings=2)


class CaptionEncoder(nn.Module):
    """Word ids (B, L) -> Context: word and place embeddings, then two transformer layers, so
    that a colour's token can know which direction follows it. Empty caption: no tokens."""

    def __init__(self, d=32, length=9, seed=0):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.words = nn.Embedding(len(WORDS), d)
            self.place = nn.Parameter(0.02 * torch.randn(length, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True)
            self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, word_ids):
        mask = word_ids > 0
        safe = mask.clone()
        safe[:, 0] |= ~mask.any(dim=1)  # an empty caption keeps one token, then is masked
        h = self.layers(self.words(word_ids) + self.place, src_key_padding_mask=~safe)
        return Context(h * mask[..., None], mask)


class Captioned(nn.Module):
    """model(z, t, word_ids) -> velocity: Book 12's DiT on the clip latent, 2 x 2 patches of 8
    frames (128 tokens), reading the caption by cross-attention."""

    def __init__(self, d=96, seed=0):
        super().__init__()
        self.text = CaptionEncoder(seed=seed)
        self.dit = DiT(4, 8, patch=2, d=d, heads=4, layers=4, frames=8, context_dim=32,
                       seed=seed)

    def null_cond(self, n):
        return torch.zeros(n, 9, dtype=torch.long)  # the empty caption

    def forward(self, z, t, cond):
        return self.dit(z, t, self.text(cond))


if __name__ == "__main__":
    vae, model = autoencoder(), Captioned()
    clip = torch.zeros(2, 16, 3, 32, 32)
    z = vae.encode(clip)[0]
    print("autoencoder:", sum(p.numel() for p in vae.parameters()), "parameters;",
          tuple(clip.shape[1:]), "->", tuple(z.shape[1:]))
    count = {k: sum(p.numel() for p in getattr(model, k).parameters())
             for k in ("text", "dit")}
    print("denoiser:", count["dit"], "parameters, caption encoder:", count["text"])
    words = ids(SEEN[:2])
    v = model(z, torch.rand(2), words)
    empty = model.text(model.null_cond(2))
    print(f"velocity {tuple(v.shape[1:])}; empty caption: {int(empty.mask.sum())} tokens, "
          f"finite {bool(empty.tokens.isfinite().all())}")
    opt, g = torch.optim.AdamW(model.parameters(), lr=5e-4), torch.Generator().manual_seed(0)
    batch, cond = torch.randn(32, 8, 4, 8, 8), ids(SEEN * 4)
    start = time.perf_counter()
    for _ in range(5):
        loss = fm_loss(model, batch, g, cond=cond, p_uncond=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"one training step, batch 32: {(time.perf_counter() - start) / 5:.2f} s")
