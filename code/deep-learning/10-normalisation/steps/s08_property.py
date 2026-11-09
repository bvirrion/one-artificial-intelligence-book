import torch
from lab.images import load_digits
from torch import nn


def depends_on_batch_mates(model, images, trials=20, tolerance=1e-5):
    """True if some image's output changes when its batch-mates change."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(trials):
            alone = model(images[:1].repeat(2, 1))[0]
            mates = images[torch.randint(1, len(images), (15,), generator=generator)]
            together = model(torch.cat([images[:1], mates]))[0]
            if (alone - together).abs().max().item() > tolerance:
                return True
    return False


_, _, test_x, _ = load_digits()
images = test_x.flatten(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 10))
model(images[:256])
print("training mode:", depends_on_batch_mates(model.train(), images))
print("eval mode:    ", depends_on_batch_mates(model.eval(), images))
