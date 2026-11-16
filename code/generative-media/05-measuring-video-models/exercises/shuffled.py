"""Exercise 5: real clips with their frames in a random order, under the four metrics."""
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
frame, clip = encoder("frame"), encoder("clip")
real = clips("real")
g = torch.Generator().manual_seed(0)
order = torch.stack([torch.randperm(8, generator=g) for _ in range(len(real))])
shuffled = real[torch.arange(len(real))[:, None], order]
for name, v in (("real", real), ("shuffled", shuffled)):
    print(f"{name:>8}: per-frame {vm.frechet(frame, REAL, v):5.2f}, video {vm.frechet(clip, REAL, v):6.2f}, "
          f"motion {vm.motion_distance(REAL, v):.2f}, consistency {vm.consistency(frame, v):.3f}")
