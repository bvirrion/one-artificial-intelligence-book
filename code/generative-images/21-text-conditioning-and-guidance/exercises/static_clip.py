"""At scale 10: no clipping, static clipping of the predicted clean image to [-1, 1], and
dynamic thresholding; 64 captions, one sample each."""
import _path  # noqa: F401
import torch
from lab.diffusion import ddpm_sample, guided
from lab.scenes import grade
from s02_text_model import captions_to_context
from s04_train import SCHEDULE, trained
from s06_cfg import TEST
from s07_threshold import Thresholded

net, captions = guided(trained(), 10.0), TEST[:64]
for name, model, clip in (("none", net, None), ("static", net, 1.0),
                          ("dynamic", Thresholded(net), None)):
    x = ddpm_sample(model, SCHEDULE, (64, 3, 32, 32), torch.Generator().manual_seed(0),
                    cond=captions_to_context(captions), target="v", clip_x0=clip)
    p = grade(((x + 1) / 2).clamp(0, 1), captions)
    print(f"{name:8}: all {p['all']:.3f}, place {p['place']:.3f},"
          f" values beyond [-1, 1] {(x.abs() > 1).float().mean():.3f}")
