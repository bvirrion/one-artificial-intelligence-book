"""Behaviour of chapter 24's helpers: in parallel, the tools take the critical path; in
sequence, the sum; a turn's spans do not overlap in sequence; the answer streams after FIRST."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from desk import MEDIAN, NEEDS, critical_path, draw, parallel, sequential  # noqa: E402
from turn import FIRST, first_token, turn  # noqa: E402


def end(times):
    return max(e for _, e in times.values())


def test_parallel_takes_the_critical_path():
    rng = random.Random(0)
    for _ in range(200):
        lat = draw(rng)
        assert abs(end(sequential(lat)) - sum(lat.values())) < 1e-9
        assert abs(end(parallel(lat)) - sum(lat[n] for n in critical_path(lat))) < 1e-9


def test_parallel_respects_needs():
    times = parallel(MEDIAN)
    for n, needs in NEEDS.items():
        assert all(times[n][0] >= times[d][1] - 1e-12 for d in needs)


def test_turn_spans_and_first_token():
    spans = turn(MEDIAN)
    for a, b in zip(spans, spans[1:], strict=False):
        assert b[2] >= a[3] - 1e-12
    answer = spans[-1]
    assert answer[0] == "answer" and abs(first_token(spans) - (answer[2] + FIRST)) < 1e-12
    assert end(parallel(MEDIAN)) < end(sequential(MEDIAN))
