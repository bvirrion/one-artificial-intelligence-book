"""Five generators under four metrics, and the rank each metric gives them."""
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


frame, clip = encoder("frame"), encoder("clip")
scores = {}
for name in vm.GENERATORS:
    video = clips(name)
    scores[name] = [vm.frechet(frame, REAL, video), vm.frechet(clip, REAL, video),
                    vm.motion_distance(REAL, video), vm.consistency(frame, video)]
sign = (1, 1, 1, -1)  # rank 1 is the smallest distance and the largest consistency
order = [sorted(scores, key=lambda n, m=m: sign[m] * scores[n][m]) for m in range(4)]
ranks = {n: [o.index(n) + 1 for o in order] for n in scores}
print(f"{'':>9} | per-frame   video  motion  consistency | ranks")
for n, s in scores.items():
    print(f"{n:>9} | {s[0]:9.2f} {s[1]:7.2f} {s[2]:7.2f} {s[3]:12.3f} | {ranks[n]}")
