"""Two PNG panels: the anchors one scene's objects claim, and the trained detector's boxes on held-out
scenes before and after NMS."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
SCALE = 5
TRUTH, ANCHOR, FOUND = (255, 255, 255), (255, 200, 0), (255, 120, 0)


def enlarge(image):
    big = np.kron(image, np.ones((1, SCALE, SCALE), np.float32))
    return Image.fromarray((big.transpose(1, 2, 0) * 255).round().astype(np.uint8))


def draw(img, boxes, colour, width=2):
    d = ImageDraw.Draw(img)
    for b in np.asarray(boxes).reshape(-1, 4):
        d.rectangle([float(v) * SCALE for v in b], outline=colour, width=width)


def panels(images, gap=10):
    w, h = images[0].size
    out = Image.new("RGB", (len(images) * w + (len(images) - 1) * gap, h), (255, 255, 255))
    for k, im in enumerate(images):
        out.paste(im, (k * (w + gap), 0))
    return out


if __name__ == "__main__":
    from detector import anchors, assign, data, detect, trained
    from lab.detscenes import images
    OUT.mkdir(parents=True, exist_ok=True)
    _, val = data()
    a = anchors()
    scene = val[int(sys.argv[1]) if len(sys.argv) > 1 else 4]
    img = enlarge(scene.image)
    d = ImageDraw.Draw(img)
    for k in range(1, 8):
        d.line([(k * 8 * SCALE, 0), (k * 8 * SCALE, 64 * SCALE)], fill=(230, 230, 230), width=1)
        d.line([(0, k * 8 * SCALE), (64 * SCALE, k * 8 * SCALE)], fill=(230, 230, 230), width=1)
    t = assign(a, scene.boxes)
    draw(img, a[t > 0], ANCHOR, 2)
    draw(img, scene.boxes, TRUTH, 2)
    img.save(OUT / "anchors.png")
    np.savetxt(OUT / "anchors.csv", np.c_[a[t > 0], t[t > 0]], fmt="%.1f", delimiter=",",
               header="x0,y0,x1,y1,object", comments="")

    model = trained()
    picks = [val[i] for i in (2, 8, 16)]
    raw = detect(model, images(picks), a, nms_at=None)
    kept = detect(model, images(picks), a, nms_at=0.5)
    row = []
    for s, r, k in zip(picks, raw, kept, strict=True):
        before, after = enlarge(s.image), enlarge(s.image)
        draw(before, r[0][r[1] > 0.3], FOUND, 2)
        draw(after, k[0][k[1] > 0.3], FOUND, 2)
        row += [before, after]
    panels(row).save(OUT / "nms.png")
    print("boxes above 0.3 before / after NMS:", [int((r[1] > 0.3).sum()) for r in raw],
          [int((k[1] > 0.3).sum()) for k in kept], "anchors positive:", int((t > 0).sum()))
