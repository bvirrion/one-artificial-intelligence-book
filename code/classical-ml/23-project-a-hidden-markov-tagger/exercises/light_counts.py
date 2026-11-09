"""Exercise 1: how often 'light' and 'back' carry each tag in training, and what the baseline does with them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s02_baseline import TRAIN, MostFrequentTag  # noqa: E402


def main():
    model = MostFrequentTag(TRAIN)
    return {w: (dict(model.counts[w].most_common()), model.tag([w])[0]) for w in ("light", "back", "that")}


if __name__ == "__main__":
    print(main())
