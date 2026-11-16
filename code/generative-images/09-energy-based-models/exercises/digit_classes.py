"""Exercise 6: the digit energy by class, and on digits it never saw: flipped, inverted, shifted."""
import _path  # noqa: F401
import torch
from lab.images import load_digits
from s10_digits import train_digits

E, _ = train_digits()
_, _, x_test, y_test = load_digits()
with torch.no_grad():
    e = E(x_test)
    print("class      " + " ".join(f"{c:6d}" for c in range(10)))
    print("mean energy" + " ".join(f"{e[y_test == c].mean():6.3f}" for c in range(10)))
    for name, x in (("test digits", x_test), ("flipped left-right", x_test.flip(3)),
                    ("upside down", x_test.flip(2)), ("inverted", 1 - x_test),
                    ("shifted 2 pixels", torch.roll(x_test, 2, 3))):
        ex = E(x)
        print(f"{name:18s}: mean energy {ex.mean():6.3f}; P(test digit below it)"
              f" {(e[:, None] < ex[None, :]).float().mean():.3f}")
