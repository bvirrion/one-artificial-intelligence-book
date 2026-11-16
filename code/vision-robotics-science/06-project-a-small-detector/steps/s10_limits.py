"""What this detector cannot do, printed honestly: a shape it never saw (a ring), and a
real photograph from scikit-learn's sample images, cut and shrunk to 64 x 64."""
import numpy as np
from lab.detscenes import SHAPES, make_scene
from sklearn.datasets import load_sample_image
from smalldet import detect, trained

model = trained()
ring = make_scene(5, n_objects=(1, 1), radii=(9.0, 9.0), shapes=("circle",),
                  background_kind="plain")
yy, xx = np.mgrid[0:64, 0:64]
(x0, y0, x1, y1), = ring.boxes
hole = np.hypot(xx - (x0 + x1) / 2, yy - (y0 + y1) / 2) < 5        # punch out the middle
ring.image[:, hole] = 0.5
small = load_sample_image("china.jpg")[:420:7, 100:520:7]          # 60 x 60 of 427 x 640
pic = np.zeros((3, 64, 64), np.float32)
pic[:, 2:62, 2:62] = small.transpose(2, 0, 1) / 255.0             # a black border
for name, image in [("ring", ring.image), ("photograph", pic)]:
    scene = type("S", (), {"image": image})()
    boxes, scores, labels = detect(model, [scene], threshold=0.3)[0]
    print(f"{name}: {len(boxes)} boxes above 0.3; the three most confident:")
    for b, p, k in list(zip(boxes, scores, labels, strict=True))[:3]:
        print(f"  {SHAPES[k]} {p:.2f} at {np.round(b).astype(int).tolist()}")
