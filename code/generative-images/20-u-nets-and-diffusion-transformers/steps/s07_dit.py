import sys

from lab.denoisers import DiT
from s02_down_up import CH18  # noqa: F401  (puts chapters 18 and 19 on the path)
from s02_shapes import run  # chapter 18
from s04_images import T, pixels  # chapter 18
from s04_unscaled import judge, line  # chapter 19
from s05_planted import rescaled  # chapter 18
from s06_symptom import unit  # chapter 18

SETTINGS = {"dit-p4": {}, "dit-p4-random": {"ada_zero": False}, "dit-p7": {"patch": 7}}
STEPS = {"dit-p4-long": 17700}  # the pixel U-Net's 6,000 steps, in operations


def dit(name):
    """A diffusion transformer on 28 x 28 images: patches of 4 (49 tokens), width 64,
    four blocks, adaLN-Zero; trained with chapter 18's loop, schedule and v target."""
    settings = {"patch": 4, "d": 64, "heads": 4, "layers": 4, **SETTINGS.get(name, {})}
    return run(name, __file__, lambda: DiT(1, 28, **settings), pixels, (1, 28, 28),
               rescaled(T), steps=STEPS.get(name, 6000))


def losses(saved, every=1000):
    curve = saved["losses"]
    return [sum(curve[i:i + every]) / every for i in range(0, len(curve), every)]


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    dit(sys.argv[2])
elif __name__ == "__main__":
    model, saved = dit("dit-p4")
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, {model.tokens} tokens")
    print("loss per 1,000 steps: " + " ".join(f"{v:.3f}" for v in losses(saved)))
    print(line("diffusion transformer", judge(unit(saved))))
