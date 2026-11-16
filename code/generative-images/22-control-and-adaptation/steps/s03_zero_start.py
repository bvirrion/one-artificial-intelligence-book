import torch
import torch.nn.functional as F
from lab.scenes import make_scenes
from s01_layout import layouts
from s02_control import Controlled
from s02_text_model import captions_to_context  # chapter 21
from s04_train import trained  # chapter 21

if __name__ == "__main__":
    base, scenes = trained(), make_scenes(8, seed=2)
    g = torch.Generator().manual_seed(0)
    x, t = torch.randn(8, 3, 32, 32, generator=g), torch.rand(8, generator=g)
    cond = captions_to_context(scenes.captions)
    with torch.no_grad():
        before = base(x, t, cond)
        for zero in (True, False):
            model = Controlled(base, zero)
            model.layout = layouts(scenes)
            change = (model(x, t, cond) - before).abs()
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"joins {'at zero' if zero else 'random '}: {trainable:,} trainable,"
                  f" output changed by {change.mean():.4f} (largest {change.max():.4f})")
    print(f"frozen model: {sum(p.numel() for p in base.parameters()):,} parameters,"
          f" mean output size {before.abs().mean():.4f}")
    model.layout = F.avg_pool2d(layouts(scenes), 2)  # a map at half the image's resolution
    try:
        model(x, t, cond)
    except RuntimeError as err:
        print(f"a 16 x 16 map: {str(err)[:78]}")
