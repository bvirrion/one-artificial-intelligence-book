import dataclasses

import torch
from lab.scenes import COLOURS, check_caption, render, shape_mask
from s01_partial import SCENES, regenerate

NAMES = list(COLOURS)
NEXT = dict(zip(NAMES, NAMES[1:] + NAMES[:1], strict=True))  # red -> green, and round


def recolour(scenes):
    """Each scene's object in the next colour: the edited captions and the renderer's exact
    edited images."""
    objects = [[dataclasses.replace(o, colour=NEXT[o.colour]) for o in objs]
               for objs in scenes.objects]
    captions = [c.replace(o[0].colour, NEXT[o[0].colour]) for c, o in
                zip(scenes.captions, scenes.objects, strict=True)]
    return captions, torch.stack([render(objs) for objs in objects])


def outside(scenes, grow=1.0):
    """1 where no object of the original scene comes within grow pixels, else 0."""
    masks = [sum(torch.from_numpy(shape_mask(o.shape, o.centre, o.radius + grow, 32))
                 for o in objs) for objs in scenes.objects]
    return (torch.stack(masks) == 0).float()[:, None]


def scores(images, captions, target, keep):
    """Edit success (the new colour), the whole edited caption, the change outside the
    object, and the distance to the exact edited image."""
    rows = [check_caption(im, c) for im, c in zip(images, captions, strict=True)]
    changed = ((images - SCENES.images).abs() * keep).sum() / (3 * keep.sum())
    share = [sum(r[key] for r in rows) / len(rows) for key in ("colour", "all")]
    return (*share, float(changed), float((images - target).abs().mean()))


if __name__ == "__main__":
    captions, target = recolour(SCENES)
    print("edit:", SCENES.captions[0], "->", captions[0])
    keep = outside(SCENES)
    for k in (30, 50, 70):
        colour, passed, changed, error = scores(regenerate(SCENES.images, captions, k),
                                                captions, target, keep)
        print(f"step {k}: new colour {colour:.3f}, caption {passed:.3f}, change outside"
              f" {changed:.3f}, from exact {error:.3f}")
