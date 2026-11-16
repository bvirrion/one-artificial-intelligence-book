"""What the chapter's code does, on untrained models (no cached run): unit embeddings, the
converter's shapes and bottleneck, crops in order, the equal error rate, the consent check."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import vc  # noqa: E402
from measure import convert, eer  # noqa: E402
from s11_consent import REGISTRY, checked_convert  # noqa: E402


def test_speaker_embeddings_are_unit_vectors():
    e = vc.SpeakerEncoder()(torch.randn(3, 70, 40))
    assert e.shape == (3, 64) and torch.allclose(e.norm(dim=1), torch.ones(3), atol=1e-5)


def test_converter_bottleneck_and_whole_utterances():
    model = vc.Converter(width=4)
    assert model.content(torch.randn(2, 64, 40)).shape == (2, 4, 16)
    assert model(torch.randn(2, 64, 40), torch.randn(2, 64)).shape == (2, 64, 40)
    assert convert(model, torch.randn(61, 40), torch.randn(64)).shape == (61, 40)


def test_crops_keep_order():
    frames = [torch.full((80, 40), float(i)) for i in range(5)]
    out = vc.crops(frames, 64, torch.Generator().manual_seed(0))
    assert out.shape == (5, 64, 40) and out[:, 0, 0].tolist() == [0, 1, 2, 3, 4]


def test_equal_error_rate():
    rate, threshold = eer([0.91, 0.85, 0.80, 0.62], [0.70, 0.55, 0.30, 0.20, 0.10, 0.05])
    assert round(rate, 3) == 0.208 and 0.62 < threshold <= 0.70
    assert eer([0.9, 0.8], [0.1, 0.2])[0] == 0.0


def test_consent_refuses_unknown_voices_and_uses():
    assert set(REGISTRY) == {"S1", "S2", "S3", "S4", "S5", "S6"}
    with pytest.raises(PermissionError):
        checked_convert(None, None, None, "R7")
    with pytest.raises(PermissionError):
        checked_convert(None, None, None, "S5", "advertising")
