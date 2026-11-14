"""What ch. 23 relies on: the granularity check finds exactly the counts that print as a mean,
the gain interval is a Welch interval, and the fictional paper's two planted typos are the
only impossible means."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from paper import APPENDIX, TABLE  # noqa: E402
from paperchecks import counts, gain, looks  # noqa: E402


def test_counts_brute_force():
    for items, seeds in ((58, 5), (273, 1), (397, 5)):
        total = items * seeds
        for mean in (96.55, 96.65, 70.70, 97.78, 97.87, 50.00, 100.00):
            brute = [k for k in range(total + 1) if f"{100 * k / total:.2f}" == f"{mean:.2f}"]
            assert counts(mean, items, seeds) == brute, (mean, items, seeds)


def test_one_decimal():
    assert counts(88.6, 273, decimals=1) == [242] and counts(86.2, 109, decimals=1) == [94]


def test_gain():
    est, low, high = gain(10.0, 1.0, 12.0, 1.0, 5)
    assert est == 2.0 and abs((high - low) / 2 - 2.306 * (0.4 ** 0.5)) < 1e-3


def test_paper():
    bad = [(t, m) for t, (n, s, m1, _, m2, _) in TABLE.items() for m in (m1, m2)
           if not counts(m, n, s)]
    assert bad == [("digits", 97.87), ("wine", 96.65)]
    assert APPENDIX["baseline"][1] == 1 and APPENDIX["ours"][1] == 4
    assert looks(1, 2, 0) == 2
