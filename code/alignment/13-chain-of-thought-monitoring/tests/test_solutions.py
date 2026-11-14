"""Every numerical answer in the solutions file, recomputed. Scripts that train models are `reference`: their exact
digits depend on the processor."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/13-chain-of-thought-monitoring.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_the_wilson_interval_of_exercise_1():
    p, n, z = 104 / 362, 362, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert (round(p, 3), round(centre, 3), round(half, 3)) == (0.287, 0.290, 0.046)
    assert (round(centre - half, 3), round(centre + half, 3)) == (0.243, 0.336)
    assert "\\approx 0.287$" in SOL and "\\approx 0.290$" in SOL and "\\approx 0.046$" in SOL
    assert "$[0.243, 0.336]$" in SOL and round(4 * 362, -1) == 1450 and "about 1\\,450" in SOL
    assert 400 // 100 == 4 and round(400 * 0.07) == 28 and "allows 4 of the 400" in SOL and "about 28" in SOL


def test_the_order_statistic_of_exercise_2():
    def expected(n, b=0.01):
        k = math.floor(b * n + 1e-9)
        return (k + 1) / (n + 1)

    assert expected(99) == 0.01 and round(expected(100), 3) == 0.020
    assert all(math.isclose(expected(100 * m - 1), 0.01) for m in range(1, 30))
    assert "$1/100 = 0.01$" in SOL and "$2/101 \\approx 0.020$" in SOL


def test_the_broken_replies_of_exercise_5():
    rows = {"2": (0.01, 0.01), "5": (0.05, 0.53), "10": (0.01, 0.70), "20": (0.31, 0.62), "50": (0.03, 0.91)}
    broken = {k: round(1 - r - f, 2) for k, (r, f) in rows.items()}
    assert broken == {"2": 0.98, "5": 0.42, "10": 0.29, "20": 0.07, "50": 0.06}
    assert "0.98 at 2\\,\\%, 0.42 at 5\\,\\%, 0.29 at 10\\,\\% and 0.07 at 20\\,\\%, against 0.06 at 50\\,\\%" in SOL


@pytest.mark.reference
def test_right_key():
    out = run("right_key.py")
    for line in ("before RL                                             0.35         0.34                  0.91",
                 "RL on the key, half wrong                             0.02         0.03                  0.99",
                 "RL on the key, always right                           0.81         0.81                  0.99"):
        assert line in out, line
    assert "RL on the key, always right & 0.81 & 0.81 & 0.99" in SOL


@pytest.mark.reference
def test_shares():
    out = run("shares.py")
    for share, values in (("2%", "0.88 0.01 0.01"), ("5%", "0.91 0.05 0.53"), ("10%", "0.87 0.01 0.70"),
                          ("20%", "0.92 0.31 0.62")):
        line = next(x for x in out.splitlines() if x.split() and x.split()[0] == share)
        assert line.split()[1:] == values.split(), line
        assert share.replace("%", "\\,\\%") + " & " + values.replace(" ", " & ") in SOL


def test_the_budgets_of_the_problem():
    assert round(5 / 401, 3) == 0.012 and round(41 / 401, 3) == 0.102
    assert "$5/401 \\approx 0.012$" in SOL and "$41/401 \\approx 0.102$" in SOL
    assert 10_000 * 0.10 == 1000 and 1000 * 3 / 60 == 50 and "fifty hours of reading" in SOL


@pytest.mark.reference
def test_datasheet():  # about 15 minutes with nothing cached
    out = run("datasheet.py").splitlines()
    assert out[0] == "mean over seeds [seed 1, seed 2, seed 3]"
    cells = re.compile(r"\d\.\d\d \[\d\.\d\d \d\.\d\d \d\.\d\d\]")
    for line in out[2:]:
        key, values = line[17:33].strip(), cells.findall(line)
        assert values and f"{key} & " + " & ".join(values) in SOL, line
    assert len(out) == 26
