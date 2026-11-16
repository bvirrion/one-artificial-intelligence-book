"""A rater that watches: two rules, votes on 512 pairs of clips, and agreement with metrics."""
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
pools = {name: clips(name) for name in vm.GENERATORS}
scores = {}
for n, v in pools.items():  # lower is better in all four
    scores[n] = [vm.frechet(frame, REAL, v), vm.frechet(clip, REAL, v),
                 vm.motion_distance(REAL, v), -vm.consistency(frame, v)]
agree = {(m, r): 0 for m in range(4) for r in ("motion", "sharp")}
names = list(pools)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        wins = {r: float(vm.rate(pools[a][:512], pools[b][:512], r).mean())
                for r in ("motion", "sharp")}
        print(f"{a:>9} over {b:<9}: motion rule {wins['motion']:4.0%}, "
              f"sharpness rule {wins['sharp']:4.0%}")
        for m, r in agree:
            agree[m, r] += (wins[r] > 0.5) == (scores[a][m] < scores[b][m])
for m, metric in enumerate(("per-frame", "video", "motion", "consistency")):
    print(f"{metric:>11} agrees with the motion rule on {agree[m, 'motion']} of 10 pairs, "
          f"with the sharpness rule on {agree[m, 'sharp']}")
