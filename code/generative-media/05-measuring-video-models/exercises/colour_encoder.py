"""Exercise 8: a clip encoder trained to read only the colour, and the video distance it gives."""
from pathlib import Path

import lab.videometrics as vm
import torch
from lab import videogen
from lab.gentrain import train_steps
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
video, tracks = videogen.moving_squares(2048, seed=0)
target = vm.clip_targets(video, tracks)[:, 5:]  # the colour alone
colour = vm.ClipEncoder()
colour.head = torch.nn.Linear(vm.D, 3)
train_steps(colour, lambda m, x, y, g: (m.head(m(x)) - y).pow(2).mean(), (video, target), 2000,
            batch=64, lr=1e-3, warmup=100)
full = encoder("clip")
for name in vm.GENERATORS:
    v = clips(name)
    print(f"{name:>9}: video distance, full features {vm.frechet(full, REAL, v):6.2f}, "
          f"colour features {vm.frechet(colour.eval(), REAL, v):6.2f}")
