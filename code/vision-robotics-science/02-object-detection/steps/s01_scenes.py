"""Generated scenes for detection: one printed with its truth, and counts over a thousand."""
import numpy as np
from lab.detscenes import SHAPES, make_scene, make_scenes

scene = make_scene(6)
print("image", scene.image.shape, scene.image.dtype)
for box, label, meta in zip(scene.boxes, scene.labels, scene.meta, strict=True):
    print(f"{SHAPES[label]:>8} {meta['colour']:>5}  box {box.astype(int).tolist()}"
          f"  hidden {meta['occluded']:.2f}")

scenes = make_scenes(1000, seed=0)
counts = np.bincount([len(s.boxes) for s in scenes], minlength=5)
sides = np.concatenate([s.boxes[:, 2:] - s.boxes[:, :2] for s in scenes])
print("scenes with 1, 2, 3, 4 objects:", counts[1:].tolist())
print("objects per class:", np.bincount(np.concatenate([s.labels for s in scenes])).tolist())
print(f"box sides from {sides.min():.0f} to {sides.max():.0f} pixels,"
      f" median {np.median(sides):.0f}")
