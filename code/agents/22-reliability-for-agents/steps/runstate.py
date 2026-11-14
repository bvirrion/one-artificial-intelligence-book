"""The run state, saved before every action: where the run is, its random state, the budget
used and the transcript so far, written by atomic replacement."""
import json
from pathlib import Path

from billing import Biller
from lab.runcache import atomic_json


class Saving:
    """Biller's policy, saving the run state after it reads a result and before it acts."""
    def __init__(self, biller, path, run_id):
        self.biller, self.path, self.run_id, self.steps = biller, Path(path), run_id, 0

    def __call__(self, messages, schemas):
        self.biller.observe(messages)
        atomic_json({"run": self.run_id, "done": self.biller.done, "steps": self.steps,
                     "rng": self.biller.rng.getstate(), "transcript": messages}, self.path)
        self.steps += 1
        return self.biller.act()


def resume(path, todo, seed, rng=True):
    """A Biller at the saved place, with the saved random state unless rng is False."""
    state = json.loads(Path(path).read_text(encoding="utf8"))
    biller = Biller(todo, seed, done=state["done"])
    if rng:
        version, internal, gauss = state["rng"]
        biller.rng.setstate((version, tuple(internal), gauss))
    return biller, state
