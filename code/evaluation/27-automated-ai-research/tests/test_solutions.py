"""Every numerical answer in the solutions file, recomputed. The hand answers run in no time;
the scripts read cached trials (minutes when the cache is cold), so they are `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/27-automated-ai-research.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    se = math.sqrt(0.92 * 0.08 / 200)
    assert round(se, 3) == 0.019 and round(se * 200) == 4
    assert "$\\sqrt{0.92 \\times 0.08/200} = 0.019$, 1.9 points, about four images" in SOL
    assert round(0.77 / 2.20, 2) == 0.35 and round(0.95 / 1.90, 2) == 0.5
    assert round(0.52 / 2.2, 2) == 0.24 and "about a quarter" in SOL
    assert round(math.sqrt(0.95 * 0.05 / 100) * 100, 1) == 2.2
    # half a point at 80% power and 5% level, paired sd 0.135 per image
    assert round((1.959964 + 0.841621) ** 2 * 0.135 ** 2 / 0.005 ** 2, -2) == 5700
    assert "about 5,700 images" in SOL


@pytest.mark.reference
def test_scripts():
    out = run("thresholdout_loop.py")
    for text in ("threshold 0.02: reported +3.6 points, fresh test +1.15",
                 "threshold 0.04: reported +3.6 points, fresh test +0.58"):
        assert text in out, text
    out = run("val_size.py")
    for text in ("50 +2.00 +0.74 37%", "100 +3.80 +0.58 15%", "200 +2.20 +0.77 35%"):
        assert text in out, text
    out = run("no_seed.py")
    for text in ("with seed edits claimed +2.20, fresh +0.77, seed changed in 80% of loops",
                 "without claimed +1.90, fresh +0.95"):
        assert text in out, text
    out = run("rerun.py")
    assert ("mean: claimed +2.2, rerun on validation +0.52, fresh +0.77, rerun on fresh +0.64"
            in out)
    out = run("budget.py")
    for text in ("10 +0.70 +0.62 0.08", "30 +2.10 +1.42 0.68", "100 +2.50 +1.64 0.86",
                 "300 +2.90 +1.55 1.35"):
        assert text in out, text
    out = run("weekend.py")
    for text in ("the loop claimed +2.0, fresh +0.42 [-0.33, +1.17]",
                 "the loop survival share 35%; runs whose interval excludes 0: 3 of 5",
                 "random search claimed +2.5, fresh +2.01 [+1.00, +3.01]",
                 "random search survival share 54%; runs whose interval excludes 0: 4 of 5"):
        assert text in out, text
    for text in ("reports a gain of 3.6 points", "1.90 points and keep 0.95",
                 "from 0.08 to 1.35 points", "0.84 [$-0.12$, 1.79]"):
        assert text in SOL, text
