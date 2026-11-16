import sys

from s01_acceptance import reference
from s04_images import images
from s06_symptom import summary, unit


def flow():
    """The same network, data and loop; only the objective and the sampler change."""
    return images("flow", __file__, kind="flow")


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    flow()
elif __name__ == "__main__":
    _, saved = flow()
    print(f"flow, 50 Euler steps: {summary(unit(saved), reference())}")
    print(f"last 500 steps: loss {sum(saved['losses'][-500:]) / 500:.4f}")
