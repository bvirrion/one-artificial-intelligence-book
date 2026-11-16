"""Chart data: the video distance's mean and spread over 8 draws against the number of clips (s07)."""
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
OUT = CHAPTERS.parents[1] / "figdata" / "generative-media" / Path(__file__).resolve().parents[1].name
clip = encoder("clip")
ref = vm.features(clip, REAL)
feats = {name: vm.features(clip, clips(name)) for name in ("real", "video", "latent")}
g = torch.Generator().manual_seed(0)
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "sample_size.csv", "w", encoding="utf8") as f:
    f.write("n,real,real_sd,video,video_sd,latent,latent_sd\n")
    for n in (64, 128, 256, 512, 1024, 2048):
        cells = []
        for v in feats.values():
            draws = [(torch.randperm(2048, generator=g)[:n], torch.randperm(2048, generator=g)[:n])
                     for _ in range(8)]
            d = torch.tensor([genmetrics.fid_from_features(ref[i], v[j]) for i, j in draws])
            cells += [f"{d.mean():.3f}", f"{d.std():.3f}"]
        f.write(f"{n}," + ",".join(cells) + "\n")
