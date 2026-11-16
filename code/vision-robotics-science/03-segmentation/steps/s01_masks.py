"""Scenes with masks: a class map, one label per pixel, printed as characters for one crop."""
import numpy as np
from lab.detscenes import SHAPES, make_scene, make_scenes


def class_map(scene):
    """0 for the background, 1 + the class of the object seen at each pixel."""
    out = np.zeros(scene.image.shape[1:], np.int64)
    for mask, label in zip(scene.masks, scene.labels, strict=True):
        out[mask] = label + 1
    return out


scene = make_scene(6)
m = class_map(scene)
print("0 background;", ", ".join(f"{k + 1} {name}" for k, name in enumerate(SHAPES)))
for row in m[36:52, 22:38]:
    print("".join(".cstx"[v] for v in row))
labels = np.concatenate([class_map(s).ravel() for s in make_scenes(1000, seed=0)])
pixels = np.bincount(labels, minlength=5)
print("share of pixels:", " ".join(f"{p:.3f}" for p in pixels / pixels.sum()))
