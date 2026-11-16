"""Exercise 8: the fine-tuned model with parts of its state hidden at test time: the hand's
place, and the distance pushed so far, set to zero."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import rollout  # noqa: E402
import vla  # noqa: E402


class Hidden:
    def __init__(self, model, columns):
        self.model, self.columns = model, columns

    def act(self, images, states, words, arms, g):
        states = np.array(states)
        states[:, self.columns] = 0
        return self.model.act(images, states, words, arms, g)


model = vla.trained()
for name, cols in (("nothing", []), ("the hand's place", [6, 7]), ("the distance pushed", [9])):
    runs = rollout.episodes(Hidden(model, cols), vla.SEEN)
    print(f"hiding {name:20s}: {rollout.rate(runs):.0%} succeed")
