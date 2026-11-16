from s01_partial import SCENES
from s04_invert import SOME, error, invert_and_rebuild

SCALES = (1.0, 2.0, 3.0, 5.0, 7.5, 10.0)

if __name__ == "__main__":
    for scale in SCALES:
        noise, rebuilt = invert_and_rebuild(50, scale)
        off = ((rebuilt - SCENES.images[:SOME]).abs().amax(1) > 0.1).float().mean()
        print(f"guidance {scale:4}: mean error {error(rebuilt):.4f}, pixels off by over 0.1"
              f" {off:5.1%}, inverted noise std {noise.std():.3f}")
