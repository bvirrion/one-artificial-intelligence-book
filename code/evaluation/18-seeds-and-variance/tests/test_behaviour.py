"""What ch. 18 relies on, with no long run: CI checks this. A run with init = order = s is
chapter 17's run with seed s; the two halves of the seed act separately; the exact ranking
chance behaves as a probability should."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from digits import CONTROL, RECIPE, acc, right_ranking, same, train  # noqa: E402


def test_recipe_is_chapter_17s_new_one():
    assert RECIPE == {"warmup": 100, "batch": 32, "epochs": 40, "lr": 3e-3, "hidden": 64,
                      "decay": 0.0}
    assert CONTROL == {**RECIPE, "warmup": 0} and same(3, 5) == [(5, 5), (6, 6), (7, 7)]


def test_halves_of_the_seed_act_separately():
    cfg = {**RECIPE, "epochs": 1}
    base = train(cfg, 0, 0)
    assert len(base) == 300 and set(base) <= {"0", "1"} and base == train(cfg, 0, 0)
    assert train(cfg, 1, 0) != base and train(cfg, 0, 1) != base


def test_right_ranking():
    scores = [290 / 300, 291 / 300, 292 / 300, 293 / 300]
    assert abs(right_ranking(scores, 1, 0.0) - 0.5) < 1e-12
    assert right_ranking(scores, 1, 10 / 300) == 1.0
    a, b = right_ranking(scores, 1, 1 / 300), right_ranking(scores, 4, 1 / 300)
    assert 0.5 < a < b < 1.0
    assert abs(acc("1101") - 0.75) < 1e-12
