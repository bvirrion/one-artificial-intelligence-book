"""Skip connections: the U-Net of segnets.py, two levels down and up, against the FCN on the
same scenes (each trained once, then read from the cache)."""
import numpy as np
from lab.detscenes import images, make_scene
from segnets import boundary_error, class_map, data, mean_iou, predict, trained

(_, val) = data()
truth = np.stack([class_map(s) for s in val])
for net in ("fcn", "unet"):
    model = trained(net)
    pred = predict(model, images(val))
    miou, per_class = mean_iou(pred, truth)
    print(f"{net:>4}: mean IoU {miou:.3f}, boundary error {boundary_error(pred, truth):.2f},"
          f" per class {np.round(per_class, 3).tolist()}")
for row in predict(model, make_scene(6).image[None])[0, 36:52, 22:38]:
    print("".join(".cstx"[v] for v in row))
