"""The same idea in an image: a +-1 pattern of the key, 0.02 in amplitude, on a 64 x 64 scene;
the detector after noise, a crop, both, and a halving of the resolution."""
import numpy as np
from media import detect_image, image, mark_image

if __name__ == "__main__":
    plain = image()
    marked = mark_image(plain)
    noise = np.random.default_rng(0).normal(0.0, 0.05, plain.shape)
    halved = marked.reshape(3, 32, 2, 32, 2).mean((2, 4))
    cases = {"plain": plain, "marked": marked, "noise, sd 0.05": marked + noise,
             "crop 48 x 48": marked[:, 5:53, 9:57],
             "crop and noise": (marked + noise)[:, 5:53, 9:57],
             "plain, cropped": plain[:, 5:53, 9:57],
             "halved and restored": np.repeat(np.repeat(halved, 2, 1), 2, 2)}
    for name, img in cases.items():
        print(f"{name:<20} z {detect_image(img):5.2f}")
    wrong = max(detect_image(marked[:, 5:53, 9:57], key) for key in range(1000, 1020))
    print(f"crop, 20 wrong keys: largest z {wrong:.2f}")
