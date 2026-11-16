"""The simulated lab and the loop, without a trained model: distinct candidates and hits,
unbiased measurements, expected improvement, loops that never measure twice, batches,
the hit counter, replicates, and the lookup reader."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import reread  # noqa: E402
import simlab  # noqa: E402


@pytest.fixture(scope="module")
def lab():
    return simlab.Lab(n=300, seed=5)


def test_library_is_distinct_and_hits_are_the_top(lab):
    assert len(set(lab.keys)) == 300 and lab.draws >= 300
    assert lab.hits.sum() >= 3 and lab.truth[lab.hits].min() >= lab.truth[~lab.hits].max()
    again = simlab.Lab(n=300, seed=5)
    assert np.array_equal(again.truth, lab.truth) and np.allclose(again.x, lab.x)
    drawn = simlab.Lab(n=300, seed=5, distinct=False)
    assert drawn.draws == 300 and len(set(drawn.keys)) <= 300


def test_measurements_are_unbiased(lab):
    rng = np.random.default_rng(0)
    lab.noise = 0.5
    values = [lab.measure(3, rng) for _ in range(4000)]
    lab.noise = 0.05
    assert abs(np.mean(values) - lab.truth[3]) < 0.03 and abs(np.std(values) - 0.5) < 0.03


def test_expected_improvement_by_hand():
    ei = simlab.expected_improvement(np.array([1.8, 1.2]), np.array([0.1, 0.6]), 2.0)
    assert np.round(ei, 5).tolist() == [0.00085, 0.02544]
    more = simlab.expected_improvement(np.array([1.0, 1.0]), np.array([0.1, 0.5]), 1.2)
    assert (ei >= 0).all() and more[1] > more[0]


@pytest.mark.parametrize(("batch", "diverse"), [(1, False), (4, False), (4, True)])
def test_loop_never_measures_twice(lab, batch, diverse):
    order, seen = simlab.closed_loop(lab, 30, np.random.default_rng(1), batch=batch,
                                     diverse=diverse)
    assert len(order) == len(seen) == 30 and len(set(order.tolist())) == 30
    if diverse:
        for start in range(10, 30, 4):
            x = lab.x[order[start:start + 4]]
            gaps = np.linalg.norm(x[:, None] - x[None], axis=-1)[np.triu_indices(len(x), 1)]
            assert (gaps >= 1.0).all()


def test_forest_loop_and_stop_at_hit(lab):
    order, _ = simlab.closed_loop(lab, 300, np.random.default_rng(2), "forest",
                                  stop_at_hit=True)
    assert lab.hits[order[-1]] and not lab.hits[order[:-1]].any()
    assert simlab.hours_to_hit(lab, order) == len(order)


def test_hours_to_hit_and_random_search(lab):
    misses = np.flatnonzero(~lab.hits)[:5]
    hit = np.flatnonzero(lab.hits)[0]
    assert simlab.hours_to_hit(lab, np.r_[misses, hit]) == 6
    assert simlab.hours_to_hit(lab, misses) == 6
    order = simlab.random_search(lab, 300, np.random.default_rng(0))
    assert sorted(order.tolist()) == list(range(300))


def test_replicate_picks_among_the_top(lab):
    rng = np.random.default_rng(3)
    order, seen = simlab.closed_loop(lab, 20, rng)
    pick, mean = simlab.replicate(lab, order, seen, rng, top=3, times=50)
    assert pick in order[np.argsort(seen)[-3:]] and abs(mean - lab.truth[pick]) < 0.05


def test_lookup_reads_only_its_text():
    text = "Every proton carries one positive charge, the same for all of them. Then more."
    look = reread.Lookup(text)
    assert look.complete("Read this: every proton carries one positive charge", 10) == ", the same"
    assert look.complete("A sentence the text never contains, at any length at all", 10) == ""
