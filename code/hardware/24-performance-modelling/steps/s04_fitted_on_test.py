"""Fit the model's two free numbers, the share of peak and a cost per operator call, to the
six steps s03 measured, and judge it twice: on those six, then on four shapes it never saw,
timed here. Measured on the laptop."""
import re
from pathlib import Path

from lab.perfmodel import fit_overhead, gpt_ops
from lab.timing import interleave
from laptop import laptop, shape, trainer

S03 = (Path(__file__).resolve().parents[1] / "outputs" / "s03_validate_here.txt").read_text()
rows = re.findall(r"^([\d ]+?) +[\d.]+ ms +([\d.]+) ms", S03, re.M)
fit_shapes = [tuple(map(int, s.split())) for s, _ in rows]
fit_ops = [gpt_ops(*shape(*s)) for s in fit_shapes]
fit_times = [float(m) / 1e3 for _, m in rows]


def rms(errors):
    return (sum(e * e for e in errors) / len(errors)) ** 0.5


def errors(hw, ops, times):
    return [hw.compute_time(o) / t - 1 for o, t in zip(ops, times, strict=True)]


best = None
for u in [k / 100 for k in range(20, 101)]:  # each share of peak with its best cost per call
    o = fit_overhead(fit_ops, fit_times, laptop(utilisation=u))
    hw = laptop(utilisation=u, op_overhead=max(o, 0.0))
    if best is None or rms(errors(hw, fit_ops, fit_times)) < best[0]:
        best = rms(errors(hw, fit_ops, fit_times)), hw
u, us = round(best[1].utilisation, 2), round(best[1].op_overhead * 1e6, 1)  # as printed
hw = laptop(utilisation=u, op_overhead=us * 1e-6)
print(f"fitted: utilisation {hw.utilisation:.2f}, cost per call {hw.op_overhead * 1e6:.1f} us")
e = errors(hw, fit_ops, fit_times)
print("judged on the six it was fitted to: " + " ".join(f"{x:+.1%}" for x in e)
      + f"; RMS {rms(e):.1%}")

HELD_OUT = [(32, 2, 1, 4, 32), (256, 4, 2, 8, 64), (64, 2, 2, 4, 256), (128, 4, 4, 64, 32)]
runs = interleave({s: trainer(*shape(*s)) for s in HELD_OUT}, rounds=5, repeat=3)
print("held out: d heads layers B T  predicted    measured [q10, q90]        error")
e = []
for s in HELD_OUT:
    predicted, t = hw.compute_time(gpt_ops(*shape(*s))), runs[s]
    e.append(predicted / t.median - 1)
    print(f"{' '.join(map(str, s)):28}{predicted * 1e3:7.2f} ms {t.ms(2):27}{e[-1]:+7.1%}")
print(f"RMS over the four held out: {rms(e):.1%}")
