"""Motion from optical flow: the speed of each pair of frames, and its distance from real."""
from pathlib import Path

import lab.videometrics as vm
import torch
from lab import videogen
from lab.stepruns import trained

CHAPTERS = Path(__file__).resolve().parents[2]
STEPS = {2: CHAPTERS / "02-temporal-attention/steps/s05_train_joint.py",
         3: CHAPTERS / "03-spacetime-patches/steps/s08_latent_diffusion.py"}


def train(name):
    if name in ("frame", "clip"):
        return vm.train_encoder(name)
    return {"clips": vm.generate(name, lambda chapter, other: trained(STEPS[chapter], other))}


# The training runs: two encoders and 2,048 clips of three models, about 15 min, then cached.
REAL, _ = videogen.moving_squares(2048, seed=1)  # the reference: clips no model trained on


def clips(name):
    if name in ("real", "frozen"):
        return vm.generate(name, load=None).float()
    return trained(__file__, name)["clips"].float()


def encoder(kind):
    model = vm.FrameEncoder() if kind == "frame" else vm.ClipEncoder()
    model.load_state_dict(trained(__file__, kind)["state"])
    return model.eval()


def spread(speeds):
    return " ".join(f"{v:.2f}" for v in speeds.quantile(torch.tensor([0.1, 0.5, 0.9])))


print(f"{'reference':>9}: flow speed 10/50/90 % {spread(vm.flow_speeds(REAL))} px a frame")
for name in vm.GENERATORS:
    video = clips(name)
    print(f"{name:>9}: flow speed 10/50/90 % {spread(vm.flow_speeds(video))} px a frame; "
          f"motion distance {vm.motion_distance(REAL, video):.2f}")
