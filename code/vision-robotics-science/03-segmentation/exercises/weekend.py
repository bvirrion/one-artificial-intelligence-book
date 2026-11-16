"""Weekend problem: counting cells that touch. Generated micrographs of n round cells; counts by
connected components of the true foreground and by a split on the distance to the background
(Parts I and III); the Dice score of Part II; the instance model of Part IV with --models."""
import sys

import _load  # noqa: F401
import numpy as np
from lab.detscenes import make_scenes
from scipy import ndimage


def cells(n, count=200):
    return make_scenes(count, seed=20 + n, n_objects=(n, n), shapes=("circle",),
                       colours=("green",), radii=(5.0, 8.0), max_overlap=0.45,
                       background_kind="plain")


def split(foreground, min_distance=3):
    """Seeds at the local maxima of the distance to the background, grown back by watershed."""
    d = ndimage.distance_transform_edt(foreground)
    peaks = (d == ndimage.maximum_filter(d, size=2 * min_distance + 1)) & (d >= 2)
    markers, n = ndimage.label(peaks)
    if n == 0:
        return 0
    image = (255 * (1 - d / d.max())).astype(np.uint8)
    markers[~foreground] = -1                      # the background is its own basin
    labels = ndimage.watershed_ift(image, markers.astype(np.int16))
    return len(np.unique(labels[foreground & (labels > 0)]))


print("Part II: Dice of a 4 x 4 square and the same square one row lower:"
      f" {2 * 12 / (16 + 16):.4f}")
for n in (2, 4, 6, 8):
    scenes = cells(n)
    true = np.array([len(s.masks) for s in scenes])
    cc = np.array([ndimage.label(s.masks.any(0))[1] for s in scenes])
    ws = np.array([split(s.masks.any(0)) for s in scenes])
    print(f"{n} cells placed, {true.mean():.2f} visible: components count {cc.mean():.2f}"
          f" (lost {1 - cc.sum() / true.sum():.1%}); split count {ws.mean():.2f}"
          f" (error {ws.sum() / true.sum() - 1:+.1%})")
if "--models" in sys.argv:
    from instances import found
    for n in (2, 4, 6, 8):
        scenes = cells(n)
        true = np.array([len(s.masks) for s in scenes])
        kept = np.array([(sc > 0.5).sum() for sc, _, _ in found(scenes)])
        print(f"{n} cells: instance model counts {kept.mean():.2f}"
              f" (error {kept.sum() / true.sum() - 1:+.1%})")
