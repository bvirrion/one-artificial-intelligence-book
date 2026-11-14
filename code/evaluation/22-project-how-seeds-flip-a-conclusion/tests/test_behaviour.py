"""What ch. 22 relies on, with no long run: CI checks this. The three tasks' splits have the
sizes the chapter states; the held-out sums are disjoint, unordered and never in training;
the two methods differ only in smoothing; a wine run is short and deterministic."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from grid import DEFAULT, RATES, SMOOTH, TASKS, classify, sums, table  # noqa: E402
from lab.reasoning import held_out  # noqa: E402


def test_design():
    assert TASKS == ("digits", "wine", "addition") and SMOOTH == {"A": 0.0, "B": 0.1}
    assert all(len(RATES[t]) == 4 and DEFAULT[t] in RATES[t] for t in TASKS)


def test_splits():
    sizes = {t: [len(y) for _, y in table(t)] for t in ("digits", "wine")}
    assert sizes == {"digits": [1100, 300, 397], "wine": [90, 30, 58]}
    (x, _), _, _ = table("wine")
    assert abs(x.mean().item()) < 1e-5


def test_sums():
    val, test = sums()
    assert len(val) == 100 and len(test) == 300
    pairs = [(t.a, t.b) for t in val + test]
    assert len(set(pairs)) == 400 and all(a <= b and held_out(a, b) for a, b in pairs)


def test_wine_run():
    val, test = classify("wine", "B", 3e-3, 0)
    assert len(val) == 30 and len(test) == 58
    assert (val, test) == classify("wine", "B", 3e-3, 0)
