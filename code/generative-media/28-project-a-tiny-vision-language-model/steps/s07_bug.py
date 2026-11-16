"""A planted bug: the stage 2 template marks the image with reserved_1, the marker chapter 23
used for audio, while the model looks for reserved_0. Trained the same way, it never sees an
image; its accuracy with the image and with a blank one."""
from common import BLANK, accuracy, show
from tiny import load

if __name__ == "__main__":
    for name in ("stage2", "bug"):
        model, tok, run = load(name)
        minutes, last = run["seconds"] / 60, run["log"][-1][1]
        print(f"{name}: trained in {minutes:.1f} min, last loss {last:.2f}")
        show("  with image", accuracy(model, tok))
        show("  blank image", accuracy(model, tok, BLANK))
