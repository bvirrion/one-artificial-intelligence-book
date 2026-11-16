"""How far the edges are: the mean distance between predicted and true edge pixels, for the
FCN, and for the truth shifted by one pixel and blurred to 1/8 and back, for scale."""
import numpy as np
import torch
import torch.nn.functional as F
from lab.detscenes import images
from segnets import boundary_error, class_map, data, mean_iou, predict, trained

model, (_, val) = trained("fcn"), data()
truth = np.stack([class_map(s) for s in val])
shifted = np.roll(truth, 1, axis=2)                           # every label one pixel right
onehot = F.one_hot(torch.tensor(truth), 5).permute(0, 3, 1, 2).float()
coarse = F.interpolate(F.avg_pool2d(onehot, 8), size=(64, 64), mode="bilinear")
coarse = coarse.argmax(1).numpy()
for name, pred in [("truth moved 1 pixel", shifted), ("truth at 1/8 and back", coarse),
                   ("FCN", predict(model, images(val)))]:
    print(f"{name:>21}: boundary error {boundary_error(pred, truth):.2f} pixels,"
          f" mean IoU {mean_iou(pred, truth)[0]:.3f}")
