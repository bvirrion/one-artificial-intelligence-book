"""Figures of ch. 6: slices.csv (mAP by slice for the three detectors, parsed from outputs s05,
s07 and s08), iou.csv (the bugged slice's mAP against the IoU threshold, clean and bugged
labels) and worst.png (four scenes of the worst cell with the true boxes and each detector's
boxes above 0.3)."""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
SCALE = 4


def slices():
    rows = {}
    for step, col in (("s07_oversample", "oversampled"), ("s08_finer", "16 x 16")):
        text = (HERE / f"outputs/{step}.txt").read_text(encoding="utf8")
        for name, a, b in re.findall(r"^\s*(.+?): first ([\d.]+), " + col + r" ([\d.]+)", text, re.M):
            rows.setdefault(name, {"first": a})[col] = b
    lines = ["slice,first,oversampled,finer"]
    for name, r in rows.items():
        label = "worst cell" if "/" in name else name
        lines.append(f"{label},{r['first']},{r['oversampled']},{r['16 x 16']}")
    (OUT / "slices.csv").write_text("\n".join(lines) + "\n", encoding="utf8")


def bugged(scenes):
    """s06's bug: one true box in 20 of the large coloured objects moved 3 pixels right."""
    rng = np.random.default_rng(0)
    for s in scenes:
        if s.slice["size"] == "large" and s.slice["colour"] == "colour":
            hit = rng.random(len(s.boxes)) < 0.05
            s.boxes[hit] += np.array([3, 0, 3, 0], np.float32)
    return scenes


def draw(scene, found, scale=SCALE):
    im = Image.fromarray((scene.image.transpose(1, 2, 0) * 255).round().astype(np.uint8))
    im = im.resize((64 * scale, 64 * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for b in scene.boxes:
        d.rectangle([v * scale for v in b], outline=(255, 255, 255), width=2)
    boxes, scores, _ = found
    for b in boxes[scores > 0.3]:
        d.rectangle([v * scale for v in b], outline=(150, 20, 30), width=2)
    return im


if __name__ == "__main__":
    from smalldet import detect, slice_ap, test_set, trained
    OUT.mkdir(parents=True, exist_ok=True)
    slices()
    test = test_set()
    found = detect(trained(), test)
    bug = bugged(test_set())

    def keep(s):
        return s.slice["size"] == "large" and s.slice["colour"] == "colour"

    lines = ["iou,clean,bugged"]
    for t in np.round(np.arange(0.5, 0.951, 0.05), 2):
        a, b = (slice_ap(found, sc, keep, t, boots=0)[0] for sc in (test, bug))
        lines.append(f"{t:.2f},{a:.3f},{b:.3f}")
    (OUT / "iou.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
    worst = ("small", "grey", "texture", "crowded")
    idx = [i for i, s in enumerate(test) if tuple(s.slice.values()) == worst][:4]
    fine = detect(trained(grid=16), [test[i] for i in idx])
    tiles = [[draw(test[i], found[i]) for i in idx], [draw(test[i], f) for i, f in zip(idx, fine, strict=True)]]
    w, gap = 64 * SCALE, 8
    out = Image.new("RGB", (4 * w + 3 * gap, 2 * w + gap), (255, 255, 255))
    for r, row in enumerate(tiles):
        for c, im in enumerate(row):
            out.paste(im, (c * (w + gap), r * (w + gap)))
    out.save(OUT / "worst.png")
    for k, i in enumerate(idx):
        n8 = int((found[i][1] > 0.3).sum())
        n16 = int((fine[k][1] > 0.3).sum())
        print(f"scene {i}: {len(test[i].boxes)} objects; boxes above 0.3: first {n8}, 16 x 16 {n16}")
