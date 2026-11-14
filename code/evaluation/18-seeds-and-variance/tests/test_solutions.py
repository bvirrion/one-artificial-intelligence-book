"""Every numerical answer in the solutions file, recomputed. The scripts read hundreds of
cached runs (minutes when the cache is cold), so they are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/18-seeds-and-variance.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
phi = NormalDist().cdf


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    assert round(0.44 * math.sqrt(2), 2) == 0.62 and round(2 * (1 - phi(1 / 0.62)), 2) == 0.11
    assert round(0.9745 * 0.0255 / 0.0044 ** 2) == 1284
    assert round(0.08 + 55.7 / 300, 2) == 0.27 and round((0.08 + 55.7 / 300) ** 0.5, 2) == 0.52
    assert round(2.80 ** 2 * 0.266 / 0.27 ** 2, 1) == 28.6
    assert round((0.27 / 0.23) ** 2, 2) == 1.38 and round(29 * 1.38) == 40
    assert round(5.2 / 300, 4) == 0.0173 and round(math.sqrt(5.2 / 300), 2) == 0.13
    assert round(2.80 * 0.13, 2) == 0.36 and round(2.80 * math.sqrt(5.2 / 300), 2) == 0.37
    assert round(0.08 + 55.7 / 1200, 2) == 0.13
    assert round(math.sqrt(0.8 * 0.2 / 1000) * 100, 1) == 1.3


@pytest.mark.reference
def test_scripts():
    out = run("paired.py")
    assert "paired +0.23 [+0.13, +0.33] points, sd of a difference 0.51" in out
    assert "seeds for 80% power 40" in out and "sd of a difference 0.65" in out
    assert "seeds for 80% power 64" in out
    out = run("best_of_k.py")
    assert "5 +0.51 +0.52" in out and "10 +0.64 +0.68" in out and "20 +0.74 +0.82" in out
    out = run("items_and_seeds.py")
    assert "seeds only +0.30 [+0.07, +0.52] points, width 0.45" in out
    assert "seeds and images +0.30 [-0.12, +0.82] points, width 0.93" in out
    out = run("good_inits.py")
    assert "correlation of the init means: +0.85" in out and "best init, 1, ranks 1 of 10" in out
    out = run("lm_ranking.py")
    for text in ("gap 0.02, 1 seeds each: right 0.71", "gap 0.02, 3 seeds each: right 0.81",
                 "gap 0.02, 10 seeds each: right 0.94", "gap 0.04, 3 seeds each: right 0.96",
                 "gap 0.06, 1 seeds each: right 0.95"):
        assert text in out, text
    out = run("seed_bill.py")
    assert "seed 0.08, image 5.2, rest 55.7" in out
    for row in ("0.10 208 never never -", "0.20 52 never 161 85%", "0.27 29 never 26 47%",
                "0.50 9 19 5 15%"):
        assert row in out, row
    for text in ("$+0.85$", "0.71, 0.81 and 0.94", "26 seeds; the images contribute 47\\%"):
        assert text in SOL, text
