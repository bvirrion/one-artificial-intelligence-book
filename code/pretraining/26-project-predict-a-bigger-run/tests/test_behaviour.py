"""What the chapter's protocol promises, without training: CI checks this."""
import time

import pytest
from lab.scaling import GRIDS, GridPoint, Prediction, interval_score, score, size_of


def test_the_small_runs_stay_inside_both_ranges_and_the_target_leaves_both():
    g4, target = size_of(GridPoint.tier("G4", 2**20)), GridPoint.tier("G5", 2**22)
    small = [p for name in ("core", "extra", "seeds", "ladder", "budget") for p in GRIDS[name]
             if size_of(p) <= g4 and 2**18 < p.tokens <= 2**20
             and (p.batch, p.block_size, p.peak, p.warmup, p.corpus) == (16, 64, None, None, "base")]
    assert len({(p.name, p.tokens, p.seed) for p in small}) == 13
    assert size_of(target) > max(size_of(p) for p in small) and target.tokens > max(p.tokens for p in small)
    assert all(p != target for name in GRIDS for p in GRIDS[name])  # no grid runs the target


def test_a_prediction_written_after_the_start_is_refused_and_one_written_before_is_scored(tmp_path):
    p = Prediction({"name": "toy"}, "held_out", 2.8, 2.7, 2.9)
    p.write(tmp_path / "p.json")
    with pytest.raises(ValueError):
        score(p, {"held_out": 2.8}, started=p.written)
    assert score(p, {"held_out": 2.8}, started=time.time() + 1)["inside"]


def test_the_interval_score_rewards_narrow_intervals_and_punishes_misses_by_twenty_times_at_90_percent():
    assert interval_score(2.8, 3.0, 2.9) == pytest.approx(0.2)
    assert interval_score(2.8, 3.0, 2.7) == pytest.approx(0.2 + 20 * 0.1)
    assert interval_score(2.5, 3.5, 2.7) > interval_score(2.8, 3.0, 2.79)
