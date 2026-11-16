"""Visual randomisation on chapter 17's push scene: a network that reads the block's position
from a picture, trained on pictures of one style, tested on the 'real' renderer's style,
which no training picture has."""
import locator

for style in ("sim", "random"):
    net = locator.trained(style)
    errors = {test: locator.error_cm(net, test) for test in ("sim", "random", "real")}
    print(f"trained on {style:6s}: error "
          + ", ".join(f"{t} {e:4.1f} cm" for t, e in errors.items()))
