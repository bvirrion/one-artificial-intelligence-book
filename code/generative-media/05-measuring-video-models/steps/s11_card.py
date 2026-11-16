"""A metric card: what each metric reads, where it ranks the still clip, the clips it needs."""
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
frame, clip = encoder("frame"), encoder("clip")
sets = {"reference": REAL, **{name: clips(name) for name in vm.GENERATORS}}
ff = {n: vm.features(frame, v).view(2048, 8, -1) for n, v in sets.items()}
METRICS = {  # a generator's score on its clips i against REAL's clips i; lower is better
    "per-frame": lambda n, i: genmetrics.fid_from_features(ff["reference"][i].flatten(0, 1),
                                                           ff[n][i].flatten(0, 1)),
    "video": lambda n, i: vm.frechet(clip, REAL[i], sets[n][i]),
    "motion": lambda n, i: vm.motion_distance(REAL[i], sets[n][i]),
    "consistency": lambda n, i: -float(torch.nn.functional.cosine_similarity(
        ff[n][i][:, 1:], ff[n][i][:, :-1], dim=-1).mean()),
}
READS = {"per-frame": "frames, pooled", "video": "whole clips",
         "motion": "flow, frame to frame", "consistency": "pairs of frames"}
g = torch.Generator().manual_seed(0)
full = torch.arange(2048)
print("     metric | reads                | still clip ranked | clips for a stable order")
for metric, score in METRICS.items():
    ranked = sorted(vm.GENERATORS, key=lambda n, s=score: s(n, full))
    order = score("video", full) < score("latent", full)
    need = "> 1,024"
    for n in (64, 128, 256, 512, 1024):
        draws = [torch.randperm(2048, generator=g)[:n] for _ in range(8)]
        if all((score("video", i) < score("latent", i)) == order for i in draws):
            need = f"{n:,}"
            break
    print(f"{metric:>11} | {READS[metric]:<20} | {ranked.index('frozen') + 1} of 5"
          f"{'':>12}| {need:>7}")
