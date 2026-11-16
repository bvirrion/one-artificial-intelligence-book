from lab.scenes import grade
from s02_data import VAL, stored
from s05_train import FILES, generate, trained

SCALES, STEPS = (1.0, 2.0, 3.0, 5.0, 7.5), (5, 10, 25, 50)


def samples(scale, steps, scenes=VAL, seed=0):
    """Generated images for the scenes' captions, cached by setting."""
    return stored(("samples", scenes.captions[0], scale, steps, seed),
                  lambda: generate(trained()[0], scenes.captions, scale, steps, seed), *FILES)


if __name__ == "__main__":
    print("validation captions (256), DDIM 25 steps:")
    for w in SCALES:
        r = grade(samples(w, 25), VAL.captions)
        print(f"  scale {w:3}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items()))
    print("scale 3, by DDIM steps:")
    for k in STEPS:
        r = grade(samples(3.0, k), VAL.captions)
        print(f"  {k:2} steps: shape {r['shape']:.3f}, place {r['place']:.3f},"
              f" all {r['all']:.3f}")
