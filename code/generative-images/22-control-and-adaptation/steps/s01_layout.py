import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.images import SHAPES
from lab.scenes import layout_map, make_scenes

CH21 = Path(__file__).resolve().parents[2] / "21-text-conditioning-and-guidance"
sys.path.append(str(CH21 / "steps"))  # chapter 21's model, and through it chapter 18's
MAP_CHANNELS = 1 + len(SHAPES)  # the background, then one channel per shape


def layouts(scenes):
    """One-hot layout maps (n, MAP_CHANNELS, 32, 32): which shape covers each pixel."""
    labels = torch.stack([layout_map(objs) for objs in scenes.objects])
    return F.one_hot(labels, MAP_CHANNELS).permute(0, 3, 1, 2).float()


if __name__ == "__main__":
    scene = make_scenes(1, seed=2)
    print(scene.captions[0], "|", ", ".join(f"{i + 1} {s}" for i, s in enumerate(SHAPES)))
    label = layout_map(scene.objects[0])
    for row in label[::2]:  # every second row, every second column
        print("".join(".123456789"[v] for v in row[::2].tolist()))
    print("map:", tuple(layouts(scene).shape))
