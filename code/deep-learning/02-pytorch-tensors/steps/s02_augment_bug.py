import numpy as np
import torch

rng = np.random.default_rng(0)
dataset = rng.random((1000, 8, 8), dtype=np.float32)
torch.manual_seed(0)


def augment(images):
    batch = torch.from_numpy(images)
    batch += 0.1 * torch.randn_like(batch)
    return batch


print(f"before        std {dataset.std():.4f}")
for epoch in range(1, 5):
    for start in range(0, 1000, 100):
        augment(dataset[start : start + 100])
    print(f"after epoch {epoch} std {dataset.std():.4f}")
