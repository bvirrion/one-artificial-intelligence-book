"""Pictures of chapter 17's push scene in three styles, for visual randomisation: 'sim', the
colours chapter 17 trained on; 'random', every colour, the brightness and the noise drawn
per picture; 'real', a fixed style that no training picture has, a renderer standing in for
a camera. The question asked of a picture is where the block is.

    scenes(n, seed) -> block x (m), obstacle centres, hand positions
    render(block, ball, hand, look, rng) -> (3, 64, 64) uint8
    pictures(n, seed, style) -> images (n, 3, 64, 64) uint8, block x (n,)
"""
import numpy as np

WINDOW, SIZE, TABLE, BLOCK = (0.3, 1.6, -0.7, 0.6), 64, -0.5, 0.1
SIM = {"back": (0.93, 0.93, 0.9), "table": (0.55, 0.4, 0.25), "block": (0.95, 0.6, 0.15),
       "ball": (0.5, 0.5, 0.5), "hand": (0.85, 0.3, 0.2), "gain": 1.0, "noise": 0.0}
REAL = {"back": (0.32, 0.36, 0.42), "table": (0.75, 0.72, 0.62), "block": (0.75, 0.2, 0.25),
        "ball": (0.25, 0.25, 0.3), "hand": (0.95, 0.85, 0.3), "gain": 0.8, "noise": 0.04}


def scenes(n, seed):
    rng = np.random.default_rng(seed)
    block = rng.uniform(0.8, 1.4, n)
    ball = np.c_[rng.uniform(0.6, 0.8, n), rng.uniform(-0.32, -0.2, n)]
    hand = np.c_[rng.uniform(0.4, 0.75, n), rng.uniform(-0.45, -0.1, n)]
    return block, ball, hand


def style(name, rng):
    if name == "sim":
        return SIM
    if name == "real":
        return REAL
    parts = ("back", "table", "block", "ball", "hand")
    colour = {k: tuple(rng.uniform(0, 1, 3)) for k in parts}
    return {**colour, "gain": rng.uniform(0.6, 1.4), "noise": rng.uniform(0, 0.08)}


def render(block, ball, hand, look, rng):
    """The block on the table, a ball in the air, and a hand: discs and boxes on a grid."""
    x0, x1, y0, y1 = WINDOW
    xs = x0 + (np.arange(SIZE) + 0.5) / SIZE * (x1 - x0)
    ys = y1 - (np.arange(SIZE) + 0.5) / SIZE * (y1 - y0)
    px, py = np.meshgrid(xs, ys)
    image = np.ones((SIZE, SIZE, 3)) * look["back"]
    image[py < TABLE] = look["table"]
    image[np.hypot(px - ball[0], py - ball[1]) < 0.06] = look["ball"]
    box = (np.abs(px - block) <= BLOCK / 2) & (py >= TABLE) & (py <= TABLE + BLOCK)
    image[box] = look["block"]
    image[np.hypot(px - hand[0], py - hand[1]) < 0.04] = look["hand"]
    image = image * look["gain"] + rng.normal(0, look["noise"], image.shape)
    return (np.clip(image, 0, 1).transpose(2, 0, 1) * 255).round().astype(np.uint8)


def pictures(n, seed, name):
    rng = np.random.default_rng(seed + 1)
    block, ball, hand = scenes(n, seed)
    images = np.stack([render(b, o, h, style(name, rng), rng)
                       for b, o, h in zip(block, ball, hand, strict=True)])
    return images, block.astype(np.float32)
