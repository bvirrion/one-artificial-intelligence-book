import math

from lab.scenes import check_caption, find_objects, shape_mask
from s01_partial import SCENES, regenerate
from s02_sdedit import recolour
from s09_masked_edit import masked_edit


def kept(image, original):
    """How far the edited object moved (pixels), and how much of its outline it kept (IoU of
    the drawn object's mask and the original's)."""
    found = find_objects(image)
    if not found:
        return math.inf, 0.0
    a = found[0]
    moved = math.dist(a.centre, original.centre)
    ma, mb = (shape_mask(o.shape, o.centre, o.radius, 32) > 0.5 for o in (a, original))
    return moved, float((ma & mb).sum() / max(1, (ma | mb).sum()))


if __name__ == "__main__":
    captions, _ = recolour(SCENES)
    for name, images in (("SDEdit", regenerate(SCENES.images, captions, 50)),
                         ("masked", masked_edit(captions, 50))):
        rows = [kept(im, objs[0]) for im, c, objs in zip(images, captions, SCENES.objects,
                                                         strict=True)
                if check_caption(im, c)["all"]]
        moved = sum(m > 2 for m, _ in rows)
        iou = sum(i for _, i in rows) / max(1, len(rows))
        print(f"{name} at 0.5: {len(rows)} of 64 pass the edited caption, {moved} of them"
              f" moved over 2 px; outline IoU {iou:.2f}")
