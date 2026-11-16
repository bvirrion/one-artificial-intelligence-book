"""Chart data: the four metrics of the five generators (s05)."""
from pathlib import Path

import lab.videometrics as vm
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
frame, clip = encoder("frame"), encoder("clip")
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "scores.csv", "w", encoding="utf8") as f:
    f.write("generator,index,per_frame,video,motion,consistency\n")
    for i, name in enumerate(vm.GENERATORS):
        v = clips(name)
        f.write(f"{name},{i},{vm.frechet(frame, REAL, v):.3f},{vm.frechet(clip, REAL, v):.3f},"
                f"{vm.motion_distance(REAL, v):.4f},{vm.consistency(frame, v):.4f}\n")
