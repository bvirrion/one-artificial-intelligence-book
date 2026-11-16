from s01_partial import SCENES, regenerate
from s02_sdedit import outside, recolour, scores

STRENGTHS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)

if __name__ == "__main__":
    captions, target = recolour(SCENES)
    keep = outside(SCENES)
    print("strength  new colour  caption  change outside  from exact")  # exact: the renderer
    for k in STRENGTHS:
        colour, passed, changed, error = scores(regenerate(SCENES.images, captions, k),
                                                captions, target, keep)
        row = (colour, passed, changed, error)
        print(f"{k / 100:8.1f}" + "".join(f"{v:{w}.3f}" for v, w in zip(row, (12, 9, 16, 12),
                                                                       strict=True)))
