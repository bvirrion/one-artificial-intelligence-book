"""Weekend problem: fit steps to target S(B) = S0 (1 + B*/B) per seed, and step time t(B) = s + p B, from the captured
outputs of s07 and s13; then the time to target and the batch that minimises it."""
import ast
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"
steps = {int(b): ast.literal_eval(s) for b, s in
         re.findall(r"batch\s+(\d+): steps (\[[^]]*\])", (OUT / "s07_steps_to_target.txt").read_text(encoding="utf8"))}
timing = (OUT / "s13_time.txt").read_text(encoding="utf8")
alone = {int(b): float(t) / 1000 for b, t in re.findall(r"one process, batch\s+(\d+):\s+(\S+) ms", timing)}
ranks = {int(w): float(t) / 1000 for w, t in re.findall(r"(\d) ranks of 32, batch\s+\d+:\s+(\S+) ms", timing)}


def line(xs, ys):
    """Least squares y = a + b x."""
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


batches = sorted(steps)
fits = []
for seed in range(3):
    a, b = line([1 / B for B in batches], [steps[B][seed] for B in batches])  # S = S0 + S0 B* / B
    fits.append((a, b / a))
    print(f"seed {seed}: S0 = {a:5.1f} steps, B* = {b / a:6.1f}")
s0s, stars = [f[0] for f in fits], [f[1] for f in fits]
mean_star = sum(stars) / 3
se_star = (sum((x - mean_star) ** 2 for x in stars) / 2) ** 0.5 / 3**0.5
mean_s0 = sum(s0s) / 3
print(f"B* = {mean_star:.1f} +- {se_star:.1f} (standard error over 3 seeds); S0 = {mean_s0:.1f}")
small = [B for B in sorted(alone) if B <= 256]
s, p = line(small, [alone[B] for B in small])
print(f"one process, batches 32 to 256: t(B) = {1000 * s:.2f} ms + {1000 * p:.4f} ms x B")
if s > 0:
    print(f"S(B) t(B) is least at B = sqrt(s B* / p) = {(s * mean_star / p) ** 0.5:.1f}")
for B in batches:
    S = mean_s0 * (1 + mean_star / B)
    print(f"  batch {B:5d}: S(B) = {S:6.1f} steps x {1000 * alone[B]:5.1f} ms = {S * alone[B]:5.2f} s to target")
worlds = {1: alone[32], **ranks}
a, b = line(list(worlds), list(worlds.values()))
print(f"P ranks of 32: t(P) = {1000 * a:.2f} ms + {1000 * b:.2f} ms x P")
best = (a * mean_star / (32 * b)) ** 0.5
print(f"S(32 P) t(P) is least at P = sqrt(a B* / (32 b)) = {best:.2f} +- {best * se_star / mean_star / 2:.2f}")
for world in (1, 2, 4, 8):
    S = mean_s0 * (1 + mean_star / (32 * world))
    t, name = a + b * world, f"{world} rank{'s' if world > 1 else ' '}"
    print(f"  {name}: model {S:5.1f} steps x {1000 * t:5.1f} ms = {S * t:.2f} s to target")
for world, t in sorted(worlds.items()):
    S = sum(steps[32 * world]) / 3
    name = f"{world} rank{'s' if world > 1 else ' '}"
    print(f"  {name}: measured {S:5.1f} steps x {1000 * t:5.1f} ms = {S * t:.2f} s to target")
