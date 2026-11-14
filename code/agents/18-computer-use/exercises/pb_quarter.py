"""Weekend problem: clicking at a quarter scale. Grounding errors at three scales, the
smallest row hit nine times in ten, tokens, and where the unscaled clicks land."""
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grounder import ground, right, scene, train  # noqa: E402
from lab.desktop import H, W, centre, inside  # noqa: E402
from s05_size import FORM, SIZES, accuracy  # noqa: E402
from s10_cost import image_tokens  # noqa: E402

nets = {scale: train(scale) for scale in (0.5, 0.25, 0.125)}
print("Part I: errors on screens of size 1.0, rows of 18 px")
for scale, net in nets.items():
    dy, dx, hits = [], [], 0
    for seed in range(100):
        d = scene(seed, 1.0)
        found = ground(net, d.screenshot(scale))
        for name in FORM:
            p = found[name]
            hits += right(d, name, p, scale)
            if p is not None:
                cx, cy = centre(d.widgets()[name][1])
                dx.append(abs(p[0] / scale - cx))
                dy.append(abs(p[1] / scale - cy))
    over = sum(e > 9 for e in dy) / len(dy)
    print(f"1/{round(1 / scale)}: cell {4 / scale:.0f} px; median |dy| {median(dy):.1f} px, "
          f"|dx| {median(dx):.1f} px; |dy| over 9 px {over:.3f}; on target {hits / 500:.3f}")
print("Part II: hit rate by row height, and the smallest row hit 9 times in 10")
four = {}
for scale, net in nets.items():
    rates = [accuracy(net, scale, s) for s in SIZES]
    sure = [round(18 * s) for s, r in zip(SIZES, rates, strict=True) if r >= 0.9]
    task = [r ** 4 for r in rates]
    four[scale] = task[SIZES.index(1.0)]
    print(f"1/{round(1 / scale)}: " + " ".join(f"{r:.2f}" for r in rates) +
          f"; smallest {f'{min(sure)} px' if sure else 'none'}; four clicks at row 18: "
          f"{task[SIZES.index(1.0)]:.2f}")
print("Part III: tokens a screenshot, a run of 16, and a message sent right")
for scale in nets:
    shot = image_tokens(round(W * scale), round(H * scale))
    print(f"1/{round(1 / scale)}: {shot}, {16 * shot}, {16 * shot / four[scale]:.0f}")
print("Part IV: unscaled clicks at 1/4 that land on a widget at all")
landed = clicks = 0
for seed in range(200):
    d = scene(seed, 1.0)
    found = ground(nets[0.25], d.screenshot(0.25))
    for name in FORM:
        if found[name] is not None:
            clicks += 1
            landed += any(inside(box, *found[name]) for _, box in d.widgets().values()
                          if _ in ("textbox", "button"))
print(f"{landed} of {clicks}; every one in the top left {W // 4} x {H // 4} of the screen")
