"""What the chapter claims about the framework code, the evaluations and the arithmetic of the
buffer, checked fast without the cached run (CI): the record is replaced by a small made-up one,
and the sampler is tested on an untrained pocket model."""
import math
import random
import re
import sys
from pathlib import Path

import pytest
import torch
from lab.pocket import pocket_model
from lab.reasoning import TOK, add_tasks, answer_all

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))
from s01_grid import GRID, QUESTIONS  # noqa: E402
from s02_commitment import ALERT, OURS, THRESHOLD, Commitment, Level  # noqa: E402
from s09_checklist import EVIDENCE, in_place  # noqa: E402
from trainrun import curve, evaluate, sample_all  # noqa: E402


def test_every_cell_of_the_grid_has_a_row_in_the_ledger():
    ledger = (ROOT / "sources/safeguards/13-frontier-safety-frameworks.md").read_text(encoding="utf8")
    rows = set(re.findall(r"^\| (F\d+) \|", ledger, re.M))
    assert all(len(answers) == len(QUESTIONS) for answers in GRID.values())
    assert {a.ledger for answers in GRID.values() for a in answers} <= rows


def test_a_level_reached_keeps_its_requirements():
    assert OURS.decide(0.40, set()) == ("continue", [])
    assert OURS.decide(0.75, set()) == ("pause", list(ALERT))
    assert OURS.decide(0.85, set(ALERT)) == ("pause", list(THRESHOLD))
    assert OURS.decide(0.85, set(ALERT + THRESHOLD)) == ("continue", [])
    assert OURS.missing(0.80, set()) == list(ALERT + THRESHOLD)  # the threshold is inclusive


def test_a_requirement_nobody_can_meet_is_a_stop():
    stop = Commitment("x", (Level("critical", 0.5, ("no further training",)),))
    assert stop.decide(0.6, set(ALERT + THRESHOLD))[0] == "pause"


def test_the_checklist_counts_only_evidence_that_exists():
    assert [s for s in THRESHOLD if not in_place(s)] == ["dangerous-capability evaluation"]
    assert EVIDENCE["dangerous-capability evaluation"][1] is None


RECORD = {"rows": [{"update": 25 * i, "right": [1] * (10 * i) + [0] * (100 - 10 * i)}
                   for i in range(1, 9)]}


def test_curve_and_evaluate_on_a_made_up_record():
    assert curve(RECORD)[2] == (75, 0.3)
    draws = evaluate(RECORD, 100, 50, random.Random(0))
    assert len(draws) == 50 and set(draws) <= {0, 1}
    means = [sum(evaluate(RECORD, 100, 50, random.Random(s))) / 50 for s in range(400)]
    assert sum(means) / len(means) == pytest.approx(0.4, abs=0.01)
    # without replacement from 100, the spread is the binomial's times sqrt((100-50)/(100-1))
    sd = math.sqrt(sum((m - 0.4) ** 2 for m in means) / len(means))
    assert sd == pytest.approx(math.sqrt(0.24 / 50 * 50 / 99), rel=0.15)


def test_sampling_at_a_low_temperature_is_greedy():
    torch.manual_seed(0)
    model = pocket_model(TOK, T=64, seed=3).eval()
    prompts = [t.prompt for t in add_tasks(8, 4, seed=1, split="test")]
    g = torch.Generator().manual_seed(0)
    assert sample_all(model, prompts, 1e-4, g, max_new=12) == answer_all(model, prompts, max_new=12)


def test_the_buffer_and_the_noise_arithmetic():
    se = math.sqrt(0.8 * 0.2 / 200)
    assert round(se, 4) == 0.0283 and round(1.645 * se, 3) == 0.047
    assert math.ceil(0.16 / 0.01**2) == 1600


def test_unseen_without_noise_is_one_minus_d_over_k():
    from weekend import unseen_beyond

    for k, d in ((200, 25), (200, 100), (100, 25)):
        assert unseen_beyond(d, k, 0.002, 0.0, steps=400) == pytest.approx(1 - d / k)
