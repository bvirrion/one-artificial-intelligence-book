"""Exercise 5: NMS over all boxes at once against NMS inside each class, on crowded scenes."""
import _load  # noqa: F401
import numpy as np
from detector import anchors, detect, trained
from lab.detection import mean_ap, nms
from lab.detscenes import images, make_scenes

model, a = trained(), anchors()
scenes = make_scenes(300, seed=5, max_overlap=0.7)
truth = [(s.boxes, s.labels) for s in scenes]
raw = detect(model, images(scenes), a, nms_at=None)
for t in (0.3, 0.5):
    agnostic = [(b[k], sc[k], lab[k]) for b, sc, lab in raw for k in [nms(b, sc, t)]]
    per_class = []
    for b, sc, lab in raw:
        keep = np.concatenate([np.nonzero(lab == c)[0][nms(b[lab == c], sc[lab == c], t)]
                               for c in range(4)]).astype(int)
        per_class.append((b[keep], sc[keep], lab[keep]))
    print(f"NMS at {t}: all classes together mAP {mean_ap(agnostic, truth, 4)[0]:.3f},"
          f" {np.mean([len(x[1]) for x in agnostic]):.2f} boxes per image; class by class"
          f" {mean_ap(per_class, truth, 4)[0]:.3f}, {np.mean([len(x[1]) for x in per_class]):.2f}")
