"""Every numerical answer in the solutions file, recomputed. The scripts read hundreds of
cached runs (minutes when the cache is cold), so they are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/19-hyperparameter-search.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    assert 81 + 78 + 90 + 108 == 357 and 18 + 18 + 18 + 27 == 81
    assert round(-0.18 - 1.05, 1) == -1.2 and round(-0.84 - 1.34, 1) == -2.2
    assert 60 * 27 == 1620 and 4 * 27 == 108 and round(98.53 - 97.55, 2) == 0.98
    assert (60 + 4) * 27 == 1728 and 120 * 27 == 3240 and 2 * 27 * 27 == 1458
    assert 3240 + 1458 == 4698 and round(4698 / 1728, 1) == 2.7
    assert 243 // 81 * 60 * 2 + 1458 == 1818 and 10 * 5 * 27 == 1350
    assert round(100 * math.sqrt(0.98 * 0.02 / 397), 1) == 0.7
    assert "4\\,698 epochs, 2.7 times the unfair claim's 1\\,728" in SOL


@pytest.mark.reference
def test_scripts():
    out = run("grid_vs_random.py")
    for text in ("grid 4 lr x 4 warm-up best 98.33", "grid 2 x 2 x 2 x 2 best 98.67",
                 "random, 16 settings expects 98.28", "grid 4 lr x 4 warm-up: 0.69",
                 "grid 2 x 2 x 2 x 2: 0.21", "lr from 0.003231 to 0.029986"):
        assert text in out, text
    out = run("eta.py")
    for row in ("2 461 98.54 165", "3 243 98.36 93", "4 169 98.24 37", "9 123 98.17 23"):
        assert row in out, row
    out = run("budget_curve_ci.py")
    for text in ("budget 1: +0.61 [-1.21, +2.41]", "budget 2: +0.45 [-0.19, +1.09]",
                 "budget 4: +0.41 [+0.10, +0.74]", "budget 60: +0.55 [+0.35, +0.77]",
                 "budget 4: +0.46 [-0.17, +0.98]", "budget 8: +0.57 [+0.19, +0.90]",
                 "sd of a difference 0.37; with 10 seeds 80% power needs 0.33; 0.20 needs 27"):
        assert text in out, text
    out = run("rerun_top.py")
    for text in ("seed 0's choice rank 1; validation, seed 0 98.67, seeds 1-5 98.40; test, "
                 "seeds 6-10 98.04", "seeds 1-5's choice rank 3; validation, seed 0 98.67, "
                 "seeds 1-5 98.67; test, seeds 6-10 98.59",
                 "method seeds 1-5's choice rank 1; validation, seed 0 99.33, seeds 1-5 98.87; "
                 "test, seeds 6-10 98.44"):
        assert text in out, text
    out = run("smoothing_off.py")
    for text in ("validation smoothing on - off +0.83 [+0.54, +1.13]",
                 "validation off - baseline -0.13 [-0.46, +0.19]",
                 "test smoothing on - off +0.30 [+0.13, +0.48]",
                 "test off - baseline -0.10 [-0.25, +0.05]"):
        assert text in out, text
