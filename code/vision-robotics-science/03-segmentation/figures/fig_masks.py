"""Figures of ch. 3: masks.png (two held-out scenes: image, truth, FCN, U-Net), scores.csv (mean
IoU and boundary error by model, for the bars) and prompt.png (one ambiguous point and the three
masks it gets, with their predicted IoU)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
SCALE = 4
PALETTE = np.array([[1.0, 1.0, 1.0], [0.85, 0.37, 0.0], [0.0, 0.45, 0.70], [0.0, 0.62, 0.45],
                    [0.80, 0.47, 0.65]])        # background, circle, square, triangle, cross


def enlarge(rgb):
    big = np.kron(rgb, np.ones((1, SCALE, SCALE), np.float32))
    return Image.fromarray((big.transpose(1, 2, 0) * 255).round().astype(np.uint8))


def colour(labels):
    return enlarge(PALETTE[labels].transpose(2, 0, 1))


def panels(rows, gap=8):
    w, h = rows[0][0].size
    out = Image.new("RGB", (len(rows[0]) * (w + gap) - gap, len(rows) * (h + gap) - gap),
                    (255, 255, 255))
    for i, row in enumerate(rows):
        for j, im in enumerate(row):
            out.paste(im, (j * (w + gap), i * (h + gap)))
    return out


if __name__ == "__main__":
    import torch
    from lab.detscenes import images
    from prompted import data as prompt_data
    from prompted import trained as prompted
    from segnets import boundary_error, class_map, data, mean_iou, predict, trained
    OUT.mkdir(parents=True, exist_ok=True)
    _, val = data()
    truth = np.stack([class_map(s) for s in val])
    rows, lines = [], ["model,miou,boundary"]
    preds = {}
    for name, kw in [("FCN", {"net": "fcn"}), ("U-Net", {"net": "unet"}),
                     ("U-Net + Dice", {"net": "unet", "loss": "dice"})]:
        preds[name] = predict(trained(**kw), images(val))
        lines.append(f"{name},{mean_iou(preds[name], truth)[0]:.3f},"
                     f"{boundary_error(preds[name], truth):.2f}")
    (OUT / "scores.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
    for i in (3, 11):
        rows.append([enlarge(val[i].image), colour(truth[i]), colour(preds["FCN"][i]),
                     colour(preds["U-Net"][i])])
    panels(rows).save(OUT / "masks.png")

    s, k = prompt_data()[1][int(sys.argv[1]) if len(sys.argv) > 1 else 24], 0
    ys, xs = np.nonzero(s.masks[k])
    point = torch.tensor([[xs.mean() + 0.5, ys.mean() + 0.5]], dtype=torch.float32)
    with torch.no_grad():
        masks, scores = prompted(outputs=3, group=0.5)(torch.tensor(s.image[None]), point)
    row = [enlarge(s.image)]
    for m in masks[0]:
        im = enlarge(np.where(m.numpy() > 0, 0.25 + 0.75 * s.image, 0.15 * s.image))
        row.append(im)
    for im in row:
        d = ImageDraw.Draw(im)
        x, y = (point[0] * SCALE).tolist()
        d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 255, 255), width=2)
    panels([row]).save(OUT / "prompt.png")
    rows = ["mask,predicted_iou"] + [f"{j},{v:.3f}" for j, v in enumerate(scores[0].tolist())]
    (OUT / "prompt.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    print("scores.csv:", lines[1:], "prompt scores:", np.round(scores[0].numpy(), 3).tolist())
