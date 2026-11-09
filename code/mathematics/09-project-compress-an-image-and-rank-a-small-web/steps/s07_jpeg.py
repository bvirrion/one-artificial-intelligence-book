"""Pillow's JPEG at the same number of bytes: SVD is expected to lose."""
import io

import numpy as np
from PIL import Image
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)
grey = np.clip(np.round(photo), 0, 255).astype(np.uint8)
U, S, Vh = np.linalg.svd(photo, full_matrices=False)
m, n = photo.shape


def psnr(a):
    return 10 * np.log10(255 ** 2 / ((grey.astype(float) - a) ** 2).mean())


def jpeg_at(target):
    best = None
    for quality in range(1, 101):
        buffer = io.BytesIO()
        Image.fromarray(grey).save(buffer, format="JPEG", quality=quality)
        if buffer.tell() <= target:
            best = (quality, buffer.tell(), np.asarray(Image.open(io.BytesIO(buffer.getvalue())), dtype=float))
    return best


print(f"{'k':>4}{'SVD bytes':>11}{'SVD PSNR':>10}{'JPEG q':>8}{'JPEG bytes':>12}{'JPEG PSNR':>11}")
for k in (5, 10, 20, 50):
    size = 4 * k * (m + n + 1)
    rebuilt = np.clip((U[:, :k] * S[:k]) @ Vh[:k], 0, 255)
    quality, used, picture = jpeg_at(size)
    print(f"{k:4d}{size:11d}{psnr(rebuilt):10.2f}{quality:8d}{used:12d}{psnr(picture):11.2f}")
