"""A noisy rater: how many comparisons separate chapter 2's model from chapter 3's."""
import math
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
votes = vm.rate(clips("latent")[:512], clips("video")[:512], "motion")  # 1 where latent wins
q = float(votes.mean())
g = torch.Generator().manual_seed(0)
for p in (0.0, 0.1, 0.2, 0.3):
    qp = q * (1 - p) + (1 - q) * p  # the win rate a rater who flips a share p of votes sees
    n = math.ceil(((1.96 + 0.84) * math.sqrt(qp * (1 - qp)) / (qp - 0.5)) ** 2)
    v = votes[torch.randint(512, (1000, n), generator=g)]
    v = torch.where(torch.rand(1000, n, generator=g) < p, 1 - v, v)
    low = v.mean(dim=1) - 1.96 * v.std(dim=1) / math.sqrt(n)
    print(f"rater noise {p:.1f}: win rate {qp:.2f}, {n:5d} comparisons, "
          f"{(low > 0.5).float().mean():4.0%} of 1,000 studies separate them")
