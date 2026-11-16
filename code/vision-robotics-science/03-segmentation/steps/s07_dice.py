"""Background is nine pixels in ten: the U-Net trained with cross-entropy alone and with a
Dice term added, scored per class (each trained once, then read from the cache)."""
import numpy as np
from lab.detscenes import images
from segnets import boundary_error, class_map, data, mean_iou, predict, trained

(_, val) = data()
truth = np.stack([class_map(s) for s in val])
shares = np.bincount(truth.ravel()) / truth.size
print("share of held-out pixels per class:", np.round(shares, 3).tolist())
for loss in ("ce", "dice"):
    pred = predict(trained("unet", loss=loss), images(val))
    miou, per_class = mean_iou(pred, truth)
    print(f"{loss:>4}: mean IoU {miou:.3f}, boundary error {boundary_error(pred, truth):.2f},"
          f" per class {np.round(per_class, 3).tolist()}")
