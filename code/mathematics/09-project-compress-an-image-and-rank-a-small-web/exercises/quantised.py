"""Exercise 7: store the factors in 8 bits. How far does it close the gap to JPEG?"""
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


def to_bytes(x):
    """Each column to 8 bits, with its minimum and step kept as two float32 numbers."""
    low, high = x.min(axis=0), x.max(axis=0)
    step = (high - low) / 255
    return np.round((x - low) / step).astype(np.uint8), low, step


def jpeg_at(target):
    best = None
    for quality in range(1, 101):
        buffer = io.BytesIO()
        Image.fromarray(grey).save(buffer, format="JPEG", quality=quality)
        if buffer.tell() <= target:
            best = (quality, buffer.tell(), np.asarray(Image.open(io.BytesIO(buffer.getvalue())), dtype=float))
    return best


if __name__ == "__main__":
    print(f"{'k':>4}{'bytes':>8}{'8-bit PSNR':>12}{'float PSNR':>12}{'JPEG PSNR':>11}")
    for k in (10, 20, 50):
        Uq, ul, us = to_bytes(U[:, :k])
        Vq, vl, vs = to_bytes(Vh[:k].T)
        size = k * (m + n) + 4 * (4 * k + k)
        rebuilt = ((Uq * us + ul) * S[:k]) @ (Vq * vs + vl).T
        exact = (U[:, :k] * S[:k]) @ Vh[:k]
        print(f"{k:4d}{size:8d}{psnr(np.clip(rebuilt, 0, 255)):12.2f}{psnr(np.clip(exact, 0, 255)):12.2f}"
              f"{psnr(jpeg_at(size)[2]):11.2f}")
