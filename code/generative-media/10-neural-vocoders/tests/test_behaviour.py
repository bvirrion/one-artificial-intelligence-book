"""What the chapter claims about mu-law, causal stacks, upsampling generators, the STFT loss and the
discriminators, on small untrained networks (no cached run is needed)."""
import sys
from pathlib import Path

import numpy as np
import torch
from lab import vocoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s03_mulaw import linear8, mulaw_decode, mulaw_encode  # noqa: E402
from s04_tiny_wavenet import FIELD, WaveNet, per_sample  # noqa: E402
from s05_ar_cost import generate  # noqa: E402


def test_mulaw_classes_and_round_trip():
    x = np.linspace(-1, 1, 2001)
    q = mulaw_encode(x)
    assert q.min() == 0 and q.max() == 255 and np.all(np.diff(q) >= 0)
    small = np.array([0.01, -0.01, 0.002])
    assert np.all(np.abs(mulaw_decode(mulaw_encode(small)) - small) < np.abs(linear8(small) - small))


def test_padded_stack_is_causal():
    torch.manual_seed(0)
    net = WaveNet().eval()
    prev = torch.randint(256, (1, 3000))
    mel = torch.randn(1, vocoder.N_MELS, 3000)
    changed = prev.clone()
    changed[0, 2000] = (changed[0, 2000] + 7) % 256
    with torch.no_grad():
        a, b = net(prev, mel), net(changed, mel)
    moved = (a - b).abs().amax(dim=1)[0] > 1e-6
    assert not moved[:2000].any() and moved[2000] and FIELD == 1024


def test_buffered_generation_matches_one_pass():
    torch.manual_seed(1)
    net = WaveNet().eval()
    mel = torch.randn(vocoder.N_MELS, 4)
    classes, top = generate(net, mel, 400)
    previous = torch.tensor(np.concatenate([mulaw_encode(np.zeros(1)), classes[:-1]]))
    with torch.no_grad():
        logits = net(previous[None], per_sample(mel, 0, 400)[None])[0]
    assert (logits.argmax(0).numpy() == top).all()


def test_generator_is_160_times_longer_and_bounded():
    for kernels in (None, (12, 7, 6)):
        g = vocoder.Generator(kernels=kernels).eval()
        with torch.no_grad():
            y = g(torch.randn(2, vocoder.N_MELS, 7))
        assert y.shape == (2, 1, 7 * 160) and y.abs().max() < 1


def test_transposed_taps_even_only_for_multiples_of_the_stride():
    for s, k, even in ((8, 16, True), (5, 10, True), (4, 8, True), (8, 12, False), (5, 7, False)):
        pad, extra = vocoder._padding(k, s)
        conv = torch.nn.ConvTranspose1d(1, 1, k, s, pad, extra, bias=False)
        torch.nn.init.ones_(conv.weight)
        with torch.no_grad():
            taps = conv(torch.ones(1, 1, 20))[0, 0, 2 * s:3 * s]
        assert (taps.unique().numel() == 1) == even
        assert conv(torch.ones(1, 1, 20)).shape[-1] == 20 * s


def test_stft_loss_and_feature_matching():
    torch.manual_seed(0)
    x = 0.1 * torch.randn(2, 1, 4000)
    assert float(vocoder.stft_loss(x, x)) == 0
    assert float(vocoder.stft_loss(0.5 * x, x)) > 0
    assert float(vocoder.stft_loss(1e-6 * x, 1e-7 * x)) == 0  # both under the floor
    mpd = vocoder.MultiPeriodDiscriminator()
    with torch.no_grad():
        outs, again = mpd(x), mpd(x)
    assert len(outs) == 5 and all(len(feats) == 5 for _, feats in outs)
    assert float(vocoder.feature_matching(outs, again)) == 0
    assert sum(p.numel() for p in mpd.parameters()) == 168645
