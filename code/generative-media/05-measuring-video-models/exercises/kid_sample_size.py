"""Exercise 4: the kernel distance (KID) on clip features against the number of clips."""
from pathlib import Path

import lab.videometrics as vm
import torch
from lab import genmetrics, videogen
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
clip = encoder("clip")
ref = vm.features(clip, REAL)
feats = {name: vm.features(clip, clips(name)) for name in ("real", "video", "latent")}
print(f"total variance of the reference features, trace of their covariance: {ref.var(dim=0).sum():.2f}")
for n in (64, 2048):
    cells = []
    for v in feats.values():
        mean, sd = genmetrics.kid(ref, v, torch.Generator().manual_seed(0), subsets=8, size=n)
        cells.append(f"{1000 * mean:7.2f} +- {1000 * sd:5.2f}")
    print(f"{n:5d} clips, KID x 1000: real {cells[0]}, video {cells[1]}, latent {cells[2]}")
