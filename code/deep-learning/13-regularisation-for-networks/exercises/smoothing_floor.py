"""The loss floor and the best logit gap of label smoothing, for a few class counts and amounts."""
import math

for classes, eps in ((10, 0.1), (10, 0.2), (1000, 0.1), (50000, 0.1)):
    on, off = 1 - eps + eps / classes, eps / classes
    floor = -(on * math.log(on) + (classes - 1) * off * math.log(off))
    gap = math.log(on / off)
    print(f"K {classes:6d}  eps {eps}  target {on:.4f} / {off:.6f}  floor {floor:.4f}  best gap {gap:.3f}")
