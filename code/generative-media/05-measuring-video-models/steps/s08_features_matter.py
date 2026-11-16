"""The same video distance with a clip encoder that was never trained: its features decide."""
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
trained_clip, untrained_clip = encoder("clip"), vm.ClipEncoder(seed=0).eval()
for name in vm.GENERATORS:
    video = clips(name)
    trained_d = vm.frechet(trained_clip, REAL, video)
    untrained_d = vm.frechet(untrained_clip, REAL, video)
    print(f"{name:>9}: video distance, trained features {trained_d:5.2f}, "
          f"untrained features {1e5 * untrained_d:5.2f} x 1e-5")
