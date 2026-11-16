"""The chapter's pieces without training: the text model's shapes and its null condition,
cross-attention's mask, guidance at its two ends, thresholding, and the lazy checker."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from lab.diffusion import guided  # noqa: E402
from lab.scenes import make_scenes  # noqa: E402
from s02_text_model import TextToImage, captions_to_context  # noqa: E402
from s04_train import SCHEDULE  # noqa: E402
from s07_threshold import Thresholded  # noqa: E402
from s09_checker import colour_only, wrong_place  # noqa: E402


def test_text_model_shapes_and_null_condition():
    model = TextToImage()
    x, t = torch.randn(2, 3, 32, 32), torch.rand(2)
    cond = captions_to_context(["a small red disc at the top left",
                                "a large blue square left of a small yellow cross"])
    assert cond.mask.sum(1).tolist() == [8, 10]
    assert model(x, t, cond).shape == x.shape
    assert model(x, t, model.null_cond(2)).shape == x.shape


def test_guidance_ends_are_the_two_models():
    model = TextToImage().eval()
    x, t = torch.randn(2, 3, 32, 32), torch.rand(2)
    cond = captions_to_context(["a small red disc at the top left"] * 2)
    with torch.no_grad():
        c, u = model(x, t, cond), model(x, t, model.null_cond(2))
        assert torch.allclose(guided(model, 1.0)(x, t, cond), c, atol=1e-5)
        assert torch.allclose(guided(model, 0.0)(x, t, cond), u, atol=1e-5)


def test_thresholding_leaves_an_image_in_range_alone():
    class Fixed:  # a v prediction whose clean image is x0, in [-1, 1]
        def __call__(self, x, t, cond=None):
            k = (t * SCHEDULE.T).round().long()
            a = SCHEDULE.alpha_bar[k].float().sqrt().view(-1, 1, 1, 1)
            return (a * x - x0) / (1 - a ** 2).sqrt()
    x0 = torch.rand(2, 3, 32, 32) * 1.8 - 0.9
    x, t = torch.randn(2, 3, 32, 32), torch.full((2,), 0.5)
    assert torch.allclose(Thresholded(Fixed())(x, t), Fixed()(x, t), atol=1e-4)
    x0 = x0 * 3  # out of range: thresholded back inside
    a = SCHEDULE.alpha_bar[50].float().sqrt()
    v = Thresholded(Fixed())(x, t)
    assert (a * x - (1 - a ** 2).sqrt() * v).abs().max() <= 1 + 1e-4


def test_the_lazy_checker_passes_reversed_positions():
    scenes = make_scenes(20, seed=5)
    for image, caption in zip(scenes.images, scenes.captions, strict=True):
        assert colour_only(image, wrong_place(caption))
        assert wrong_place(wrong_place(caption)) == caption
