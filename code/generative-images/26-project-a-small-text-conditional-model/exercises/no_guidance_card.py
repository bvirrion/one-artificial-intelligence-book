"""The measurement card without guidance (scale 1) beside the chosen setting (scale 3)."""
import _path  # noqa: F401
from lab.scenes import grade
from s02_data import VAL
from s06_guidance import samples
from s07_card import card

for w in (1.0, 3.0):
    images = samples(w, 25)
    r, c = grade(images, VAL.captions), card(images)
    print(f"scale {w}: all {r['all']:.3f}, count {r['count']:.3f}; Frechet"
          f" {c['Frechet, samples']:.1f}, precision {c['precision']:.3f},"
          f" recall {c['recall']:.3f}")
