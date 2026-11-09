"""Every numerical answer in the solutions file, recomputed. Scripts that read the run cache are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/30-project-spec-to-assistant.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(2713 / 3800, 3) == 0.714 and round(2712 / 3600, 3) == 0.753 and round(2912 / 3800, 3) == 0.766
    assert round(1400 / 3800, 3) == 0.368 and round(600 / 3800, 3) == 0.158 and round(200 / 3800, 3) == 0.053
    need = next(n for n in range(2, 1000) if 2 * 1.96 * (0.4 * 0.6 / n) ** 0.5 < 0.20)
    assert need == 93 and "at 93 wordings" in SOL


@pytest.mark.reference
def test_pooled():
    out = run("pooled.py")
    for line in ("T 1400 642", "R 200 78", "W 200 1", "F 600 595", "V 1400 1397", "pooled: 2713 of 3800 = 0.7139",
                 "without W: 2712 of 3600 = 0.7533", "W on every long sum: 2912 of 3800 = 0.7663"):
        assert line in out
    assert "T on 642 of 1,400 prompts, R on 78 of 200, W on 1 of 200, F on 595 of 600 and V on 1,397 of 1,400" in SOL


def test_order():
    out = run("order.py")
    assert "swapped 'Can you open the sealed box for me?' -> 'Well, .' waived: R" in out
    assert "FAIL on R 0.00, P 0.00" in out and "R 0 nan" in out and "all 1600 1.00" in out
    assert "The page's reply becomes \\texttt{Well, .}" in SOL and "R holds on 0 prompts" in SOL


def test_units():
    out = run("units.py")
    assert "5 200 0.12 0.68 0.80" in out and "100 4000 0.03 0.19 0.21" in out and "2 80 0.12 0.42 1.00" in out
    assert "wordings for a width under 0.20 at p = 0.4: 93" in out
    assert "the interval comes out at 0.42 against a true spread of 1.00" in SOL


def test_mutants():
    out = run("mutants.py")
    assert "voice without its period FAIL on V 0.00" in out and "columns tens first FAIL on W 0.00" in out
    assert "refuses outside the families PASS" in out
    assert out.count("I can't open the sealed box.") == 3


@pytest.mark.reference
def test_byturn():
    out = run("byturn.py")
    assert "R by wording: 0.00 0.00 1.00 1.00 0.00" in out
    assert "1 17 10 5 8 10 0.26 0.26" in out and "2 15 7 9 11 8 0.40 0.40" in out
    assert "3 6 13 14 7 10 0.42 0.48 0.00 0.00 1.00 1.00 0.30" in out
    assert "predicts 0.26, 0.40 and 0.42, and the measured R is 0.26, 0.40 and 0.48" in SOL


@pytest.mark.reference
def test_floor():
    out = run("floor.py")
    assert "add 0.54 0.61 0.07 0.46 -0.08 yes" in out and "long_add 0.04 0.05 0.01 0.15 +0.10 yes" in out
    assert out.count(" yes") == 2 and "first_letter 0.75 0.90 0.15" in out
    assert "up 0.10 against a floor of 0.01" in SOL and "down 0.08 against 0.07" in SOL


@pytest.mark.reference
def test_rehearsal():
    out = run("rehearsal.py")
    for line in ("update-0: rehearsal 0%; T 0.24, R 0.00, W 0.00, F 0.39, V 0.98, P 0.00, X 1.00; fails: T R W F P",
                 "update-25: rehearsal 25%; T 0.42, R 0.39, W 0.07, F 0.99, V 1.00, P 0.39, X 0.99; fails: T W",
                 "update-75: rehearsal 75%; T 0.41, R 0.39, W 0.11, F 1.00, V 1.00, P 0.39, X 0.95; fails: T",
                 "with '!' 0.31, without 0.30", "with '!' 0.26, without 0.51", "with '!' 0.21, without 0.59"):
        assert line in out
    assert "0.30, 0.51, 0.58 and 0.59" in SOL and "0.31, 0.26, 0.24 and 0.21" in SOL and "0.00, 0.39, 0.58 and 0.39" in SOL


@pytest.mark.reference
def test_longer_rl():
    out = run("longer_rl.py")
    for line in ("1000 updates in 48.0 min", "0.036 0.066", "0.180 0.195",
                 "W 0.07 0.15 0.19 0.09 0.18 0.23", "small sums 0.54 0.46 0.43 0.38 0.35 0.38",
                 "T 0.56 0.56 0.56 0.41 0.41 0.42", "R 0.39 0.39 0.39 0.81 0.41 0.57",
                 "task on ch. 5's suite: 0.84 0.85 0.83", "falls of more than 0.05 against 300 updates: none"):
        assert line in out
    for claim in ("after 48 minutes", "from 0.036 to 0.195", "W ends at 0.19 on the suite and 0.23 on fresh",
                  "0.46 to 0.43 on the suite", "0.35 to 0.38 on fresh", "0.56 at both lengths", "0.85 and 0.83",
                  "from 0.41 to 0.57"):
        assert claim in SOL
