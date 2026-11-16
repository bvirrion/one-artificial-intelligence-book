"""The chapter's pieces on an untrained text-to-image model: the layout map, the control
branch's zero start, the naive model's zero start, the new word, and the adapter's switch."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from lab.lora import set_adapter  # noqa: E402
from lab.scenes import make_scenes  # noqa: E402
from s01_layout import MAP_CHANNELS, layouts  # noqa: E402
from s02_control import Controlled  # noqa: E402
from s02_text_model import TextToImage, captions_to_context  # noqa: E402
from s05_naive import Naive  # noqa: E402
from s07_teal import TEAL, WORDS, adapt, context, teal_scenes  # noqa: E402

SCENES = make_scenes(4, seed=2)
X, T = torch.randn(4, 3, 32, 32), torch.rand(4)
COND = captions_to_context(SCENES.captions)


def untrained():
    """A text-to-image model whose output layer, zero at the start, is drawn at random."""
    model = TextToImage().eval()
    torch.nn.init.normal_(model.unet.out.weight, std=0.1)
    return model


def test_layout_maps_are_one_hot():
    maps = layouts(SCENES)
    assert maps.shape == (4, MAP_CHANNELS, 32, 32)
    assert torch.equal(maps.sum(1), torch.ones(4, 32, 32))


def test_zero_joins_and_zero_channels_start_as_the_frozen_model():
    base = untrained()
    with torch.no_grad():
        before = base(X, T, COND)
        for model in (Controlled(base, zero=True), Naive(base)):
            model.layout = layouts(SCENES)
            assert torch.allclose(model(X, T, COND), before, atol=1e-5)
        random = Controlled(base, zero=False)
        random.layout = layouts(SCENES)
        assert (random(X, T, COND) - before).abs().max() > 0.01


def test_the_new_word_and_the_teal_images():
    images, captions = teal_scenes(3, seed=21)
    assert all("teal" in c for c in captions) and WORDS[-1] == "teal"
    assert context(captions).tokens.max() == len(WORDS) - 1
    inside = images[:, 1] > 0.49  # pixels fully covered by an object
    assert torch.allclose(images.permute(0, 2, 3, 1)[inside].mean(0), torch.tensor(TEAL))


def test_an_adapter_switched_off_is_the_frozen_model():
    base = untrained()
    model = adapt(base)
    for m in model.modules():
        if hasattr(m, "B"):
            torch.nn.init.normal_(m.B)
    cond = context(SCENES.captions)
    with torch.no_grad():
        assert (model(X, T, cond) - base(X, T, COND)).abs().max() > 1e-3
        set_adapter(model, False)
        assert torch.allclose(model(X, T, cond), base(X, T, COND), atol=1e-5)
