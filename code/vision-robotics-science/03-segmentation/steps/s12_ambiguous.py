"""An ambiguous prompt: a point on an object that touches others may mean the object or the
whole group. One output against three, each model trained on both readings (once, then
cached)."""
import numpy as np
import torch
from prompted import data, mask_iou, trained
from scipy import ndimage

val = data()[1]
rng = np.random.default_rng(0)
ims, points, one, group, rest = [], [], [], [], []
for s in val:
    for k, m in enumerate(s.masks):
        near = [j for j in range(len(s.masks)) if j != k and
                (s.masks[j] & ndimage.binary_dilation(m, iterations=2)).any()]
        if near:                                    # the object, and it with its neighbours
            ys, xs = np.nonzero(m)
            j = rng.integers(len(ys))
            ims.append(s.image)
            points.append([xs[j] + 0.5, ys[j] + 0.5])
            one.append(m)
            group.append(s.masks[[k, *near]].any(0))
            rest.append(group[-1] & ~m)
x, p = torch.tensor(np.stack(ims)), torch.tensor(points, dtype=torch.float32)
one, group = (torch.tensor(np.stack(a), dtype=torch.float32) for a in (one, group))
print(f"{len(x)} prompts on objects that touch another")
for outputs in (1, 3):
    with torch.no_grad():
        masks, scores = trained(outputs=outputs, group=0.5)(x, p)
    prob = torch.sigmoid(masks)
    for k in range(outputs):
        on_rest = prob[:, k][torch.tensor(np.stack(rest))].mean()
        to_one, to_group = (mask_iou(masks[:, k], t).mean() for t in (one, group))
        print(f"{outputs} out, mask {k}: IoU, object {to_one:.3f}, group {to_group:.3f};"
              f" mean probability on the neighbours {on_rest:.2f}")
    best = [mask_iou(masks, t[:, None]).max(1).values.mean().item() for t in (one, group)]
    print(f"{outputs} out: best mask's IoU, object {best[0]:.3f}, group {best[1]:.3f}")
