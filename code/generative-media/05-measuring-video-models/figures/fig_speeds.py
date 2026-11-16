"""Chart data: the share of frame pairs in each bin of flow speed, for real clips and three models (s04)."""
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
OUT = CHAPTERS.parents[1] / "figdata" / "generative-media" / Path(__file__).resolve().parents[1].name
EDGES = torch.arange(0, 3.01, 0.1)
sets = {"reference": REAL, **{n: clips(n) for n in ("per-frame", "video", "latent")}}
share = {n: torch.histc(vm.flow_speeds(v).clamp(max=2.999), 30, 0, 3) for n, v in sets.items()}
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "speeds.csv", "w", encoding="utf8") as f:
    f.write("speed,real,per_frame,video,latent\n")
    for i in range(30):
        f.write(f"{EDGES[i] + 0.05:.2f}," + ",".join(f"{s[i] / s.sum():.4f}" for s in share.values()) + "\n")
