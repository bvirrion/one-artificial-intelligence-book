"""What the chapter's code does, on untrained models (no cached run): monotonic alignment search
against every path, the denoiser's shapes, and the VITS-like loss and synthesis."""

import sys
from pathlib import Path

import numpy as np
import torch
from lab import tts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s07_mas import all_paths, viterbi  # noqa: E402


def test_mas_finds_the_best_monotonic_path():
    rng = np.random.default_rng(1)
    for n, t in ((3, 7), (4, 9), (5, 8)):
        logp = np.log(rng.dirichlet(np.ones(n), size=t).T)
        score = lambda p, lp=logp: lp[p, np.arange(len(p))].sum()  # noqa: E731
        path = tts.mas(logp)
        assert path[0] == 0 and path[-1] == n - 1 and np.all(np.diff(path) >= 0)
        assert np.all(np.diff(path) <= 1) and len(set(path)) == n
        assert abs(score(path) - max(score(p) for p in all_paths(n, t))) < 1e-9
        assert np.array_equal(path, viterbi(logp))


def test_denoiser_starts_at_zero_and_keeps_shapes():
    torch.manual_seed(0)
    model = tts.MelDenoiser()
    out = model(torch.randn(2, 50, 40), torch.tensor([0.1, 0.7]), torch.randn(2, 50, 40))
    assert out.shape == (2, 50, 40) and float(out.abs().max()) == 0.0


def test_vits_loss_and_synthesis():
    torch.manual_seed(0)
    model = tts.SmallVITS()
    b = tts.collate([tts.example(u) for u in tts.corpus(3, seed=2)])
    loss, recon, kl, dl = tts.vits_loss(model, b, 1.0)
    assert all(torch.isfinite(v) for v in (loss, recon, kl, dl)) and float(kl) >= 0
    loss.backward()
    assert model.post[0][0].weight.grad is not None
    frames, dur = model.synthesize(tts.tokens("kasi mi."))
    assert frames.shape[1] == 40 and frames.shape[0] == max(1, int(dur.sum()))
