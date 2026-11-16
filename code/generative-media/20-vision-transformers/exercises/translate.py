"""Exercise 4: the ViT and the CNN trained on 20,000 scenes, on one-object test scenes drawn
again with the object moved right by 0 to 6 pixels where it still fits: colour and shape
accuracy (the cell may change, so it is not scored)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import runs  # noqa: E402
from lab import scene_qa, scenes  # noqa: E402

if __name__ == "__main__":
    s = scenes.make_scenes(2000, runs.TEST_SEED + 1, objects=(1, 1))
    models = {kind: runs.load(kind, 20_000)[0] for kind in ("vit", "cnn")}
    print("shift   ViT colour  ViT shape   CNN colour  CNN shape   scenes")
    for dx in (0, 2, 4, 6):
        keep = [o for o in s.objects if o[0].centre[1] + dx + o[0].radius + 1 < 32]
        moved = [[scenes.Obj(o.shape, o.colour, o.size, (o.centre[0], o.centre[1] + dx),
                             o.radius) for o in objs] for objs in keep]
        x = torch.stack([scenes.render(o) for o in moved])
        y = torch.tensor(scene_qa.label_table(keep))
        row = []
        for model in models.values():
            acc = runs.accuracy(model, x, y)
            row += [acc["colour"], acc["shape"]]
        print(f"{dx:5d}   " + "   ".join(f"{a:8.1f}%" for a in row) + f"   {len(keep):6d}")
