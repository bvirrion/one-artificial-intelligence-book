"""Exercise 4: what the neighbour's wet lawn says about the sprinkler, through the rain."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s02_enumerate import prob  # noqa: E402


def main():
    s = {"sprinkler": 1}
    return (round(prob(s, {"wet": 1}), 3), round(prob(s, {"wet": 1, "neighbour": 1}), 3),
            round(prob(s, {"wet": 1, "neighbour": 0}), 3), round(prob(s, {"neighbour": 1}), 3))


if __name__ == "__main__":
    print(main())
