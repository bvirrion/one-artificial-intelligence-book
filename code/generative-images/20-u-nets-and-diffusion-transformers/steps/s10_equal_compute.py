import sys

from lab.denoisers import DiT
from s02_down_up import CH18  # noqa: F401  (puts chapters 18 and 19 on the path)
from s02_shapes import run  # chapter 18
from s04_images import T, network, pixels  # chapter 18
from s04_unscaled import judge, line  # chapter 19
from s05_planted import rescaled  # chapter 18
from s06_cost import step_cost  # chapter 19
from s06_symptom import unit  # chapter 18
from s07_dit import dit
from s08_fix import fixed  # chapter 18: the U-Net at 6,000 steps


def unet_short():
    """Chapter 18's U-Net with a third of its steps, the transformer's compute at 6,000."""
    return run("unet-2000", __file__, network, pixels, (1, 28, 28), rescaled(T), steps=2000)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    unet_short()
elif __name__ == "__main__":
    unet = step_cost(network(), (1, 28, 28), repeats=1)[0]
    dit_flops = step_cost(DiT(1, 28, patch=4, d=64, layers=4), (1, 28, 28), repeats=1)[0]
    runs = (("U-Net", 2000, unet, unet_short), ("U-Net", 6000, unet, fixed),
            ("transformer", 6000, dit_flops, lambda: dit("dit-p4")),
            ("transformer", 17700, dit_flops, lambda: dit("dit-p4-long")))
    for name, steps, flops, get in runs:
        scores = judge(unit(get()[1]))
        print(f"{steps * flops / 1e12:4.1f} TFLOP  " + line(f"{name} {steps:,}", scores))
