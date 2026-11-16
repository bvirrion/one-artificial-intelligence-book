"""Exercise 8: a cheaper copy check than edit distance: the share of each sample's 12-event
windows found anywhere in the training tunes, for the model of 4,000 tunes and the one of 20,
50 samples each; against 50 held-out tunes of the grammar."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import gen  # noqa: E402
import lms  # noqa: E402
import music  # noqa: E402

N = 12


def windows(seq):
    return {tuple(seq[i : i + N]) for i in range(len(seq) - N + 1)}


def share(seq, seen):
    w = windows(seq)
    return np.mean([x in seen for x in w]) if w else 0.0


if __name__ == "__main__":
    print(f"trained on     samples: {N}-event windows seen   held-out tunes: same")
    for name, n in (("events", 4000), ("few", 20)):
        seen = set().union(*(windows(music.events(music.tune(i)[1])) for i in range(n)))
        model = lms.lm(name)[0]
        made = [share(gen.sample_events(model, 5000 + i), seen) for i in range(50)]
        held = [share(music.events(music.tune(90_000 + i)[1]), seen) for i in range(50)]
        print(f"{n:6,d} tunes   {100 * np.mean(made):30.1f}%   {100 * np.mean(held):18.1f}%")
