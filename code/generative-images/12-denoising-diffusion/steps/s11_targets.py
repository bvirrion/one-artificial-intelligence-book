import torch
from s01_forward import T
from s02_closed_form import ALPHA_BAR
from s06_train import trained
from s07_sample import report, sample


def as_eps(model, kind, clip=None):
    """Turn a model of eps, x0 or v into a noise guess, clamping its implied x0 if asked."""
    def eps(x, t):
        a = ALPHA_BAR[(t * T).round().long()].view(-1, 1)
        out = model(x, t).double()
        if kind == "eps" and clip is None:
            return out
        x0 = {"eps": (x - (1 - a).sqrt() * out) / a.sqrt(), "x0": out,
              "v": a.sqrt() * x - (1 - a).sqrt() * out}[kind]
        x0 = x0 if clip is None else x0.clamp(-clip, clip)
        return (x - a.sqrt() * x0) / (1 - a).sqrt()
    return eps


if __name__ == "__main__":
    largest = {}
    for kind, clip in (("eps", None), ("x0", None), ("v", None), ("x0", 2.5)):
        g = torch.Generator().manual_seed(1)
        x, _ = sample(as_eps(trained(kind), kind, clip), 4000, g)
        name = kind if clip is None else f"{kind} clamped at {clip}"
        largest[name] = x.abs().max()
        print(f"{name:3s}: {report(x)}")
    print("largest |x|:", ", ".join(f"{k} {v:.2f}" for k, v in largest.items()))
