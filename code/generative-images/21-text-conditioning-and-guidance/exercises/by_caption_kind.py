"""Pass rate of one-object and two-object captions, by claim, from the cached samples."""
import _path  # noqa: F401
from lab.scenes import grade
from s06_cfg import TEST, raw_samples

for scale in (1.0, 3.0, 10.0):
    images = ((raw_samples(TEST, scale) + 1) / 2).clamp(0, 1)
    for kind in ("one object", "two objects"):
        keep = [i for i, c in enumerate(TEST) if (" at the " in c) == (kind == "one object")]
        p = grade(images[keep], [TEST[i] for i in keep])
        claims = ", ".join(f"{k} {p[k]:.3f}" for k in ("colour", "shape", "place", "all"))
        print(f"scale {scale:4}, {kind:11} ({len(keep):3}): {claims}")
