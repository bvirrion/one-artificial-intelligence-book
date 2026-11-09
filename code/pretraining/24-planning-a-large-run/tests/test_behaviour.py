"""What the chapter's lab components promise, without training: CI checks this."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from lab.chat import load_tokenizer
from lab.run import RunConfig
from lab.runplan import finish_time, plan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from sheets import LARGE, MONTH, large, month  # noqa: E402


def test_the_laptop_sheet_counts_g3_and_its_checkpoints_hold_three_copies():
    p = plan(RunConfig(steps=6000), 6000 * 16 * 64, 40_000.0, ckpt_seconds=0.1)
    assert p.parameters == 171_264 and p.updates == 6000 and p.lines["checkpoints"] == pytest.approx(1.2)
    assert p.checkpoint_bytes == 2_055_168 and p.memory["optimiser"] == 2 * p.memory["parameters"]


def test_youngs_interval_is_the_cheapest_of_the_month_runs_intervals():
    m = 50_000 / 2048 * 3600
    young = month()
    assert young.interval == pytest.approx(math.sqrt(2 * 60 * m), rel=1e-3)
    overheads = {k: month(interval=60.0 * k).seconds for k in (10, 30, 180, 720)}
    assert all(young.seconds < v for v in overheads.values())


def test_the_large_sheet_counts_the_published_shape_and_its_draws_are_seeded():
    p = large()
    assert round(p.parameters / 1e9) == 410 and LARGE.blocks == 126 and MONTH.d == 4096
    assert p.lines["updates"] / 86400 == pytest.approx(15.6e12 / (16384 * 400e12 / (6 * 405e9)) / 86400)
    a, b = finish_time(p, n=200, seed=3), finish_time(p, n=200, seed=3)
    assert np.array_equal(a, b) and a.min() > p.lines["updates"]


def test_a_decode_and_re_encode_keeps_the_tokenisers_own_ids_and_not_bytes():
    tok = load_tokenizer()
    ids = tok.encode("A sentence which is either true or false, exactly one of the two.")
    assert tok.encode(tok.decode(ids)) == ids
    assert tok.encode(tok.decode(list(b" the"))) != list(b" the")
