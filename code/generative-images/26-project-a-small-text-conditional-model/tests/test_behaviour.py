"""The project's machinery on small cases, with no training: the acceptance test, the latent
denoiser's shapes and the FLOP count."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from lab.denoisers import UNet  # noqa: E402
from lab.scenes import make_scenes  # noqa: E402
from s01_acceptance import HELD, acceptance, copies  # noqa: E402
from s04_denoiser import LatentTextToImage, captions_to_context  # noqa: E402
from s10_gpu_tier import TIERS, flops  # noqa: E402

TRAIN = make_scenes(300, seed=1, exclude=HELD)
TEST = make_scenes(64, seed=2, exclude=HELD)


def test_real_scenes_pass_and_a_blank_fails():
    assert acceptance(TEST.images, TEST.captions, TRAIN.images, 0.0)[1]
    assert not acceptance(torch.full_like(TEST.images, 0.1), TEST.captions, TRAIN.images,
                          0.0)[1]


def test_copies_are_found_and_new_scenes_are_not():
    assert copies(TRAIN.images[:20], TRAIN.images) == 1.0
    assert copies(TEST.images, TRAIN.images) == 0.0


def test_a_schedule_that_keeps_signal_fails():
    assert not acceptance(TEST.images, TEST.captions, TRAIN.images, 0.04)[1]


def test_held_out_pairs_never_reach_training():
    pairs = {(o.colour, o.shape) for objects in TRAIN.objects for o in objects}
    assert not pairs & HELD


def test_the_denoiser_keeps_the_latent_shape():
    model = LatentTextToImage()
    cond = captions_to_context(["a small red disc at the top left"] * 3)
    assert model(torch.randn(3, 4, 8, 8), torch.rand(3), cond).shape == (3, 4, 8, 8)
    assert model(torch.randn(3, 4, 8, 8), torch.rand(3), model.null_cond(3)).shape[0] == 3


def test_flops_grow_with_the_latent():
    shape, latent, _, _ = TIERS["this chapter, 32 x 32"]
    unet = UNet(4, **shape, attention=(True, True), context_dim=64)
    assert flops(unet, (4, 16, 16)) > 4 * flops(unet, latent)
