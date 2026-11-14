"""What ch. 1 relies on without a trained model: CI checks this. The suite, its fingerprint, the resampling of
s07 and the reweighting of s10, on synthetic per-task scores."""
import random
import re
from pathlib import Path
from statistics import mean, stdev

from lab.harness import Suite
from lab.tasks import FAMILIES, make_tasks

STEPS = Path(__file__).resolve().parents[1] / "steps"


def test_suite_has_600_tasks_in_six_equal_families():
    suite = Suite.from_tasks("tasks", make_tasks(600, seed=1))
    counts = {f: sum(it.meta["family"] == f for it in suite.items) for f in FAMILIES}
    assert len(suite.items) == 600 and set(counts.values()) == {100}
    assert suite.fingerprint() == "69a274962eb0"


def test_draws_differ_and_the_held_out_sets_are_other_items():
    one, two = make_tasks(600, seed=1), make_tasks(600, seed=2)
    assert [t.prompt for t in one] != [t.prompt for t in two]
    reworded = make_tasks(600, seed=1, wording="new")
    assert [t.answer for t in reworded] == [t.answer for t in one]
    assert not {t.prompt for t in reworded} & {t.prompt for t in one}


def test_resampled_spread_falls_as_one_over_root_n():
    rng = random.Random(1)
    d = [1] * 932 + [-1] * 804 + [0] * 10264
    spreads = {n: stdev(mean(rng.choices(d, k=n)) for _ in range(800)) for n in (300, 6000)}
    sd = (sum(x * x for x in d) / len(d) - mean(d) ** 2) ** 0.5
    for n, s in spreads.items():
        assert abs(s - sd / n ** 0.5) < 0.15 * sd / n ** 0.5


def test_product_mixes_sum_to_one():
    src = (STEPS / "s10_reweight.py").read_text(encoding="utf8")
    for body in re.findall(r'": \{([^}]*)\}', src):
        if "1 / 6" in body:
            continue
        weights = [float(w) for w in re.findall(r": ([0-9.]+)", body)]
        assert abs(sum(weights) - 1) < 1e-9


def test_margin_is_written_before_the_run_in_every_rule_step():
    for stem in ("s05_decision", "s06_noise", "s07_cannot_decide", "s08_can_decide", "s12_card"):
        assert "MARGIN = 0.01" in (STEPS / f"{stem}.py").read_text(encoding="utf8")
