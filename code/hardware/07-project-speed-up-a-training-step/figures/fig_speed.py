"""Chapter 7's charts. Each change's step-time ratio with its interval and the noise floor, read
from the captured outputs; the cumulative time of eager and compiled runs from s08's figures;
and the loss difference against the baseline over 200 steps for three changes (rerun here: the
losses are deterministic on this machine)."""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from project import Setup, losses  # noqa: E402
from s06_attention import FusedAttention, with_attention  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def text(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def interval(stem, name):
    m = re.search(re.escape(name) + r"[^\n]*?([\d.]+) \[([\d.]+), ([\d.]+)\]", text(stem))
    return [float(v) for v in m.groups()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    floor = float(re.search(r"noise floor from s02: ([\d.]+)", text("s04_acceptance")).group(1))
    rows = [("AdamW foreach", "s05_fused_adamw", "AdamW foreach:\n  time / baseline"),
            ("AdamW fused", "s05_fused_adamw", "AdamW fused:\n  time / baseline"),
            ("SDPA attention", "s06_attention", "SDPA attention:\n  time / baseline"),
            ("no causal mask", "s07_wrong_mask", "no causal mask:\n  time / baseline"),
            ("torch.compile", "s08_compile", "compiled / eager"),
            ("SDPA + fused", "s11_together", "SDPA + fused AdamW: measured"),
            ("all three", "s11_together", "SDPA + fused AdamW + compile: measured")]
    with open(OUT / "ratios.csv", "w", encoding="utf8") as f:
        f.write("index,name,ratio,low,high,minus,plus\n")
        for i, (name, stem, key) in enumerate(rows):
            r, lo, hi = interval(stem, key)
            f.write(f"{i},{name},{r},{lo},{hi},{r - lo:.3f},{hi - r:.3f}\n")
    with open(OUT / "floor.csv", "w", encoding="utf8") as f:
        f.write("index,low,high\n")
        for i in (-1, len(rows)):
            f.write(f"{i},{1 - floor:.3f},{1 + floor:.3f}\n")
    s08 = text("s08_compile")
    first_eager = float(re.search(r"eager (\d+) ms, compiled", s08).group(1)) / 1e3
    first_compiled = float(re.search(r"compiled ([\d.]+) s", s08).group(1))
    e = float(re.search(r"steady step: eager ([\d.]+) ms", s08).group(1)) / 1e3
    _, low, _ = interval("s08_compile", "compiled / eager")
    ratio = float(re.search(r"compiled / eager ([\d.]+)", s08).group(1))
    with open(OUT / "cumulative.csv", "w", encoding="utf8") as f:
        f.write("steps,eager,compiled,compiled_best\n")
        for n in np.unique(np.logspace(0, 5, 51).round().astype(int)):
            f.write(f"{n},{first_eager + (n - 1) * e:.3f},"
                    f"{first_compiled + (n - 1) * e * ratio:.3f},"
                    f"{first_compiled + (n - 1) * e * low:.3f}\n")

    class NoMask(FusedAttention):
        causal = False

    base = losses(Setup())
    runs = {"fused": losses(Setup(adamw={"fused": True})),
            "sdpa": losses(with_attention(FusedAttention)),
            "nomask": losses(with_attention(NoMask))}
    with open(OUT / "lossdiff.csv", "w", encoding="utf8") as f:
        f.write("step,fused,sdpa,nomask,fused_plot,sdpa_plot,nomask_plot\n")
        for i, b in enumerate(base):
            d = [abs(runs[k][i] - b) for k in runs]  # *_plot: an exact zero drawn at 1e-8
            f.write(f"{i + 1}," + ",".join(f"{v:.3e}" for v in d) + ","
                    + ",".join(f"{max(v, 1e-8):.3e}" for v in d) + "\n")


if __name__ == "__main__":
    main()
