"""Exercise 8: an SVD per block. A local low-rank model against one global one."""
import numpy as np
from sklearn.datasets import load_sample_image

photo = load_sample_image("china.jpg").mean(axis=2)
grey = np.clip(np.round(photo), 0, 255)
m, n = photo.shape


def psnr(a):
    return 10 * np.log10(255 ** 2 / ((grey - a) ** 2).mean())


def block_svd(size, rank):
    out = np.zeros_like(photo)
    numbers = 0
    for r in range(0, m, size):
        for c in range(0, n, size):
            block = photo[r:r + size, c:c + size]
            U, S, Vh = np.linalg.svd(block, full_matrices=False)
            k = min(rank, len(S))
            out[r:r + size, c:c + size] = (U[:, :k] * S[:k]) @ Vh[:k]
            numbers += k * (block.shape[0] + block.shape[1] + 1)
    return np.clip(out, 0, 255), numbers


def shared_basis(size, keep):
    """One basis for all blocks, stored once, and `keep` coefficients per block."""
    rows, cols = m // size, n // size
    cut = photo[:rows * size, :cols * size]
    blocks = cut.reshape(rows, size, cols, size).transpose(0, 2, 1, 3).reshape(-1, size * size)
    mean = blocks.mean(axis=0)
    _, _, Vh = np.linalg.svd(blocks - mean, full_matrices=False)
    basis = Vh[:keep]
    rebuilt = (blocks - mean) @ basis.T @ basis + mean
    picture = rebuilt.reshape(rows, cols, size, size).transpose(0, 2, 1, 3).reshape(rows * size, cols * size)
    target = grey[:rows * size, :cols * size]
    numbers = size * size * (keep + 1) + keep * len(blocks)
    return 10 * np.log10(255 ** 2 / ((target - np.clip(picture, 0, 255)) ** 2).mean()), numbers


if __name__ == "__main__":
    U, S, Vh = np.linalg.svd(photo, full_matrices=False)
    print(f"{'model':>16}{'numbers':>9}{'PSNR':>8}")
    for k in (20, 50):
        rebuilt = np.clip((U[:, :k] * S[:k]) @ Vh[:k], 0, 255)
        print(f"{'global k=' + str(k):>16}{k * (m + n + 1):9d}{psnr(rebuilt):8.2f}")
    for size, rank in ((64, 2), (32, 1), (32, 2), (16, 1), (8, 1)):
        picture, numbers = block_svd(size, rank)
        print(f"{f'{size}x{size} rank {rank}':>16}{numbers:9d}{psnr(picture):8.2f}")
    for keep in (1, 2, 4, 8):
        value, numbers = shared_basis(8, keep)
        print(f"{f'shared 8x8, {keep}':>16}{numbers:9d}{value:8.2f}")
