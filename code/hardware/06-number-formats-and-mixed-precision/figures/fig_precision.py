"""Chapter 6's charts. The histogram of SMALL's gradient magnitudes after 50 float32 steps, in
log2 bins, at k = 1 and k = 256 (s05's and s09's gradients); and the loss curves s06, s08 and
s09 printed, read from their captured outputs."""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from precision_runs import warm  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def gradients():
    model, _, (x, y) = warm(50)
    logits = model(x)
    logits.retain_grad()
    F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
    g = torch.cat([logits.grad.flatten(), *(p.grad.flatten() for p in model.parameters())])
    return g[g != 0].abs().double()


def curve(stem):
    lines = (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[2:]
    return [line.split() for line in lines if line.split() and line.split()[0].isdigit()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = gradients()
    with open(OUT / "histogram.csv", "w", encoding="utf8") as f:
        f.write("log2,k1,k256\n")
        e1, e256 = torch.floor(torch.log2(g)), torch.floor(torch.log2(g / 256))
        for e in range(-44, 0):
            f.write(f"{e + 0.5},{(e1 == e).double().mean() * 100:.4f},"
                    f"{(e256 == e).double().mean() * 100:.4f}\n")
    s06, s08, s09 = curve("s06_fp16_training"), curve("s08_master"), curve("s09_static_scale")
    with open(OUT / "curves.csv", "w", encoding="utf8") as f:
        f.write("step,float32,float16,bfloat16,scaled\n")
        for a, b, c in zip(s06, s08, s09, strict=True):
            assert a[0] == b[0] == c[0] and a[1] == b[1] == c[1]  # the same float32 run
            f.write(f"{a[0]},{a[1]},{a[2]},{b[2]},{c[2]}\n")
    assert math.isclose(float(s06[-1][1]), float(s09[-1][1]))


if __name__ == "__main__":
    main()
