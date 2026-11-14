"""Every numerical answer in the solutions file, recomputed. The scripts read about a hundred
cached runs (minutes when the cache is cold), so they are `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/21-debugging-research.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    sd1, sd2 = math.sqrt(0.09 / 300) * 100, math.sqrt(0.16 / 300) * 100
    assert round(sd1, 2) == 1.73 and round(10 / sd1, 1) == 5.8 and round(sd2, 2) == 2.31
    assert round(20 + 10 / sd1 * sd2, 1) == 33.3
    assert round(6 / 6, 2) == 1.00 and round(5 / 6, 2) == 0.83
    assert round(3 * 5 / 8, 2) == 1.88 and round(3 * 6 / 8, 2) == 2.25
    assert "$3 \\times 5 / 8 = 1.88$" in SOL


def test_metric_known():
    out = run("metric_known.py")
    assert "skip zero perfect 100.0, second 0.0: known-input test passes; mixed 100.0" in out
    assert "off by one perfect 0.0, second 0.0: known-input test fails" in out
    assert "correct perfect 100.0, second 0.0: known-input test passes; mixed 90.0" in out


@pytest.mark.reference
def test_scripts():
    out = run("thresholds.py")
    for text in ("honest leads: -1.00", "+0.60 +1.00", "bug leads: feature +0.73, lucky +0.93",
                 "threshold 0.25: 5 false alarms in 20, catches feature, lucky",
                 "threshold 0.50: 2 false alarms in 20, catches feature, lucky",
                 "threshold 0.75: 1 false alarms in 20, catches lucky",
                 "threshold 1.00: 0 false alarms in 20, catches none"):
        assert text in out, text
    out = run("shuffled_margin.py")
    for text in ("top2 17.0 21.3 22.7 22.3 17.7 lowest 17.0, highest 22.7",
                 "path 45.3 47.7 44.7 42.7 43.0 lowest 42.7, highest 47.7",
                 "leak 84.0 77.7 82.3 82.3 85.0"):
        assert text in out, text
    out = run("bisect_two.py")
    assert "too good: finds augment+leak; the rest scores 99.33; 6 probes" in out
    assert "shuffled: finds augment+leak, feature; the rest scores 12.33; 11 probes" in out
    out = run("lucky_power.py")
    for text in ("sd 0.63", "seeds where the gap check would fire: [22]",
                 "best of 1: the rerun check raises an alarm 25.9%",
                 "best of 2: the rerun check raises an alarm 44.2%",
                 "best of 5: the rerun check raises an alarm 73.6%",
                 "best of 10: the rerun check raises an alarm 88.0%",
                 "best of 20: the rerun check raises an alarm 95.6%"):
        assert text in out, text
    out = run("weekend.py")
    for text in ("reruns cost 5: catches 2 of 6 (feature, lucky)",
                 "gap cost 0: catches 4 of 6 (leak, feature, path, top2)",
                 "caught by one check only: lucky by reruns, fit_all by overlap",
                 "best expected cost 0.83 runs, reached by 72 of 720 orders, e.g. "
                 "sanity > overlap > metric > reruns > shuffled > gap",
                 "bugs the free checks miss: lucky",
                 "honest runs with at least one alarm: 2 of 20"):
        assert text in out, text
