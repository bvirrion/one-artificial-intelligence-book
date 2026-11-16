"""Two red circles that touch: the U-Net's class map is right almost everywhere, and the count
of connected regions is wrong."""
import numpy as np
from lab.detscenes import images, make_scenes
from scipy import ndimage
from segnets import class_map, mean_iou, predict, trained

two = make_scenes(2000, seed=7, n_objects=(2, 2), shapes=("circle",), colours=("red",),
                  max_overlap=0.4)
pairs = [s for s in two if len(s.boxes) == 2]
touching = [s for s in pairs if ndimage.label(s.masks.any(0))[1] == 1]
apart = [s for s in pairs if ndimage.label(s.masks.any(0))[1] == 2][:len(touching)]
model = trained("unet")
for name, scenes in [("apart", apart), ("touching", touching)]:
    truth, pred = np.stack([class_map(s) for s in scenes]), predict(model, images(scenes))
    counts = np.array([ndimage.label(p > 0)[1] for p in pred])
    print(f"{name:>8}: {len(scenes)} scenes; circle IoU {mean_iou(pred, truth)[1][1]:.3f};"
          f" scenes with 0, 1, 2, 3 regions: {np.bincount(counts, minlength=4)[:4].tolist()}")
