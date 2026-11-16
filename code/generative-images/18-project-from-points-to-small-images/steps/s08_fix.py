import sys

from s01_acceptance import reference
from s04_images import T, images
from s05_planted import rescaled
from s06_symptom import summary, unit


def fixed():
    return images("fixed", __file__, rescaled(T))


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    fixed()
elif __name__ == "__main__":
    ref = reference()
    for name, (_, saved) in (("copied", images()), ("rescaled", fixed())):
        print(f"{name:8}: {summary(unit(saved), ref)}")
        print(f"{'':8}  last 500 steps: loss {sum(saved['losses'][-500:]) / 500:.4f}")
