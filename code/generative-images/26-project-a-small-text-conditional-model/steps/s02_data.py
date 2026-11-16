from pathlib import Path

import torch
from lab.runcache import atomic_save, cache_dir, fingerprint
from lab.scenes import make_scenes
from s01_acceptance import HELD

TRAIN = make_scenes(20_000, seed=1, exclude=HELD)  # never a held-out colour and shape
VAL = make_scenes(256, seed=2, exclude=HELD)  # new scenes, combinations seen in training
HELD_OUT = make_scenes(256, seed=3, only=HELD)  # every object a held-out combination


def stored(key, make, *files):
    """make(), computed once and kept in the cache under this file, `files` and key."""
    path = cache_dir() / f"gi26-{fingerprint(Path(__file__), *files, key)}.pt"
    if not path.exists():
        atomic_save(make(), path)
    return torch.load(path, weights_only=False)


def pairs(scenes):
    return {(o.colour, o.shape) for objects in scenes.objects for o in objects}


if __name__ == "__main__":
    two = sum(len(o) == 2 for o in TRAIN.objects)
    print(f"training scenes {len(TRAIN.images):,}, {two:,} with two objects;"
          f" colour-shape pairs {len(pairs(TRAIN))} of 24")
    held = ", ".join(f"{c} {s}" for c, s in sorted(HELD))
    print(f"held out: {held}; in training: {len(pairs(TRAIN) & HELD)}")
    for name, s in (("validation", VAL), ("held-out", HELD_OUT)):
        print(f"{name:10}: {s.captions[0]!r}, {s.captions[1]!r}")
