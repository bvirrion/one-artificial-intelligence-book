"""What the chapter's code does, with no cached model: questions about present and absent
objects, the eager questions' share of 'yes', and the scene record as the preference."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import post  # noqa: E402
from lab import scenes  # noqa: E402

RNG = np.random.default_rng(1)
OBJECTS = [scenes.make_scene(RNG) for _ in range(400)]


def test_present_and_absent_questions():
    rng = np.random.default_rng(0)
    for objs in OBJECTS[:100]:
        have = {(o.colour, o.shape) for o in objs}
        for present in (True, False):
            q, a = post.exists(objs, rng, present)
            colour, shape = q[len("is there a "):-1].split()
            assert ((colour, shape) in have) == present and a == ("yes" if present else "no")


def test_eager_questions_are_mostly_yes():
    turns = post.eager_turns(OBJECTS, np.random.default_rng(0))
    last = [t[-1] for t in turns]
    assert all(q.startswith("is there a") for q, _ in last)
    share = np.mean([a == "yes" for _, a in last])
    assert 0.70 < share < 0.80


def test_no_other_exists_question_in_eager_turns():
    turns = post.eager_turns(OBJECTS, np.random.default_rng(0))
    assert all(sum(q.startswith("is there a") for q, _ in t) == 1 for t in turns)
