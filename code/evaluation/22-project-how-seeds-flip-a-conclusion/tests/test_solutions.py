"""Every numerical answer in the solutions file, recomputed. The scripts read the cached
grid (most of an hour of training when the cache is cold), so they are `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/22-project-how-seeds-flip-a-conclusion.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    n = 2 * (1.96 * 30.35 / 5) ** 2
    assert round(n, 1) == 283.1 and math.ceil(n) == 284 and 2 * 284 == 568
    assert 2 * 4 * 20 == 160 and 2 * 20 * 2 == 80 and round(0.043 / 0.008) == 5
    assert round(47.90 - 27.53, 2) == 20.37 and round(52.97 - 52.32, 2) == 0.65
    assert "$n = 2\\,(1.96 \\times 30.35 / 5)^2 = 283.1$" in SOL


@pytest.mark.reference
def test_scripts():
    out = run("ties.py")
    for text in ("one item is 1.72 points", "A: items wrong per seed over 20 seeds: {2: 14, 3: 6}",
                 "B: items wrong per seed over 20 seeds: {1: 4, 2: 7, 3: 9}",
                 "items that any seed of either method gets wrong: 4",
                 "same score: 152 of 400"):
        assert text in out, text
    out = run("paired_seeds.py")
    for text in ("1 seeds: own seeds 0.133, shared seeds 0.148",
                 "5 seeds: own seeds 0.089, shared seeds 0.082",
                 "20 seeds: own seeds 0.052, shared seeds 0.054"):
        assert text in out, text
    out = run("selection.py")
    for text in ("validation A at 0.002: seeds 0-19 52.32, fresh seeds 56.37",
                 "validation B at 0.001: seeds 0-19 51.82, fresh seeds 47.90",
                 "test A at 0.0005: seeds 0-19 52.97, fresh seeds 27.53"):
        assert text in out, text
    out = run("reversal_error.py")
    assert "digits, one seed: 0.133, Monte Carlo sd 0.008" in out
    assert "mean 0.154, sd 0.043, range 0.062 to 0.230" in out
    out = run("best_seed.py")
    for text in ("digits says B best of 1: 99.3% best of 3: 100.0% best of 5: 100.0%",
                 "wine says B best of 1: 31.5% best of 3: 32.5% best of 5: 31.1%",
                 "addition says B best of 1: 54.0% best of 3: 76.2% best of 5: 84.2%"):
        assert text in out, text
    out = run("weekend.py")
    for text in ("reference: digits B - A +1.05 [+0.15, +2.10]",
                 "budget 1 rates each: 0.231 0.184 0.163 0.131 0.110 0.088",
                 "budget 2 rates each: 0.110 0.091 0.080 0.058 0.052 0.041",
                 "budget 4 rates each: 0.133 0.123 0.107 0.088 0.073 0.055",
                 "cheapest under 5%: 20 seeds, 2 rates each, 80 runs, reversal 0.041",
                 "test 2 times the pool: 0.025", "test 4 times the pool: 0.013",
                 "20 seeds, 2 rates each: B - A averages +0.87",
                 "20 seeds, 4 rates each: B - A averages +0.73"):
        assert text in out, text
