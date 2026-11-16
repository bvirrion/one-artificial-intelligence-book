from pathlib import Path

import torch
from lab.diffusion import ddpm_sample, guided
from lab.runcache import atomic_save, cache_dir, fingerprint
from lab.scenes import find_objects, grade, make_scenes, parse_caption
from s02_text_model import captions_to_context
from s04_train import LAB, SCHEDULE, trained

SCALES = (0.0, 1.0, 2.0, 3.0, 5.0, 10.0)
TEST = make_scenes(200, seed=2).captions  # one sample each: the caption pass rate
SPREAD = TEST[:8]  # eight samples each: how much samples of one caption differ


def raw_samples(captions, scale, seed=0, name="text", wrap=None):
    """Samples in [-1, 1] before any clipping, cached; wrap(model) may change the network."""
    files = LAB + [Path(__file__).parent / f for f in ("s02_text_model.py", "s04_train.py")]
    key = fingerprint(*files, (name, captions, scale, seed, wrap and wrap.__doc__))
    path = cache_dir() / f"gi21-samples-{key}.pt"
    if not path.exists():
        net = guided(trained(name, 0.0 if name == "text-no-dropout" else 0.1), scale)
        net = wrap(net) if wrap else net
        g = torch.Generator().manual_seed(seed)
        x = ddpm_sample(net, SCHEDULE, (len(captions), 3, 32, 32), g,
                        cond=captions_to_context(captions), target="v")
        atomic_save(x, path)
    return torch.load(path, weights_only=True)


def spread(many):
    """How far the first object of each caption moves between its eight samples: the RMS
    distance of its centre from their mean, in pixels, averaged over the captions."""
    out = []
    for i, caption in enumerate(SPREAD):
        colour = parse_caption(caption)["objects"][0]["colour"]
        found = [[o.centre for o in find_objects(m[i]) if o.colour == colour] for m in many]
        centres = torch.tensor([f[0] for f in found if f])
        if len(centres) > 1:
            out.append(float(centres.var(0, correction=0).sum().sqrt()))
    return sum(out) / len(out)


def measure(scale, **kw):
    """Caption pass rate, diversity (spread) and saturation (share of values beyond [-1, 1]
    before clipping)."""
    x = raw_samples(TEST, scale, **kw)
    passed = grade(((x + 1) / 2).clamp(0, 1), TEST)
    many = [((raw_samples(SPREAD, scale, seed=s, **kw) + 1) / 2).clamp(0, 1)
            for s in range(1, 9)]
    return passed, spread(many), float((x.abs() > 1).float().mean())


if __name__ == "__main__":
    print("scale   all  colour  shape   size  place  spread (px)  saturated")
    for scale in SCALES:
        p, moved, saturated = measure(scale)
        claims = "  ".join(f"{p[k]:.3f}" for k in ("all", "colour", "shape", "size", "place"))
        print(f"{scale:5.1f}  {claims}  {moved:11.2f}  {saturated:9.3f}")
