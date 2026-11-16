"""Invert at guidance 1, reconstruct at 3: the order null-text inversion starts from."""
import _path  # noqa: F401
from lab.diffusion import ddim_sample, guided
from s01_partial import SCENES, SCHEDULE, captions_to_context, trained
from s04_invert import SOME, error, invert_and_rebuild

noise, rebuilt = invert_and_rebuild(50)
cond = captions_to_context(SCENES.captions[:SOME])
for scale in (1.0, 3.0):
    x = ddim_sample(guided(trained(), scale), SCHEDULE, noise.shape, None, steps=50, cond=cond,
                    target="v", x_T=noise)
    print(f"inverted at 1, rebuilt at {scale}: mean error {error(((x + 1) / 2).clamp(0, 1)):.4f}")
