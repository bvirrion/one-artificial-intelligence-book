import torch


def transform(images, generator, train):
    """Random horizontal flips as augmentation; images (N, C, H, W)."""
    if not train:
        return images  # evaluation sees the images as they are, every time
    flip = torch.rand(len(images), generator=generator) < 0.5
    out = images.clone()
    out[flip] = out[flip].flip(-1)
    return out
