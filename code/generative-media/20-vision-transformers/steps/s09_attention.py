"""What the class token reads: its attention over the 64 patches in the last block, per head,
on test scenes of one object; the share that falls on the object's patches, against the share
of the image the object covers."""
import runs
import torch
from lab.denoisers import patchify

if __name__ == "__main__":
    model = runs.load("vit", 20_000)[0]
    images, labels = runs.TEST
    one = labels[:, runs.KINDS.index("colour")] >= 0
    x = images[one][:200]
    with torch.no_grad():
        model(x)
    maps = model.vit.attention_maps()[-1][:, :, 0, 1:]  # (B, heads, 64): class token row
    on = (patchify(x, 4).std(-1) > 0.01).float()  # (B, 64): the object's patches
    print(f"{len(x)} one-object scenes; the object covers {100 * on.mean():.1f}%"
          " of the patches")
    for h in range(maps.shape[1]):
        share = (maps[:, h] * on).sum(1).mean()
        print(f"head {h}: {100 * share:.1f}% of the class token's attention on the object")
