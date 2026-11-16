"""The trained control branch with the caption dropped: what the layout alone draws."""
import _path  # noqa: F401
import torch
from lab.diffusion import ddpm_sample
from lab.scenes import find_objects, make_scenes
from s01_layout import layouts
from s04_control_train import controlled
from s04_train import SCHEDULE

model, test = controlled(), make_scenes(64, seed=12)
model.layout = layouts(test)
x = ddpm_sample(model, SCHEDULE, (64, 3, 32, 32), torch.Generator().manual_seed(0),
                cond=model.null_cond(64), target="v")
found = [find_objects(((im + 1) / 2).clamp(0, 1)) for im in x]
count = sum(len(f) == len(o) for f, o in zip(found, test.objects, strict=True))
shapes = sum(sorted(b.shape for b in f) == sorted(a.shape for a in o)
             for f, o in zip(found, test.objects, strict=True))
print(f"no caption: {count} of 64 samples have the map's number of objects,"
      f" {shapes} its shapes too")
print("colours drawn:", sorted({b.colour for f in found for b in f}))
