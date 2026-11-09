"""Exercise 2: two documented ways of counting an image's tokens (the chapter's dated box): 28-pixel patches, and
512-pixel tiles after the image is scaled down to fit in 2,048 x 2,048 and its shortest side to 768 at most, never
up, with 85 base tokens and 170 a tile."""
import math


def patches(w, h, p=28):
    return math.ceil(w / p) * math.ceil(h / p)


def tiles(w, h, base=85, tile=170):
    s = min(1.0, 2048 / max(w, h))  # fit in a 2,048-pixel square
    w, h = math.floor(w * s), math.floor(h * s)
    s = min(1.0, 768 / min(w, h))  # then the shortest side to 768
    w, h = math.floor(w * s), math.floor(h * s)
    return base + tile * math.ceil(w / 512) * math.ceil(h / 512)


for w, h in ((512, 512), (1024, 768), (1920, 1080), (768, 3000)):
    print(f"{w:4} x {h:<4}: 28-pixel patches {patches(w, h):5,}, 512-pixel tiles {tiles(w, h):5,}")
