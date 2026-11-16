"""Inpainting by replacement with a margin of 2, 4 and 6 pixels around the object."""
import _path  # noqa: F401
import s06_replace
import s07_seam
from lab.scenes import grade
from s01_partial import SCENES
from s02_sdedit import outside

for grow in (2.0, 4.0, 6.0):
    s06_replace.KNOWN = s07_seam.KNOWN = outside(SCENES, grow=grow)[:s06_replace.SOME]
    images, _ = s06_replace.inpaint(seed=int(grow))
    step, _ = s07_seam.seam(images)
    passed = grade(images, SCENES.captions[:s06_replace.SOME])["all"]
    print(f"margin {grow:.0f}: seam {step.mean():.3f}, steps above 0.1"
          f" {(step > 0.1).float().mean():.1%}, pass rate {passed:.3f}")
