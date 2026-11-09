"""Every numerical answer in the solutions file, recomputed. The scripts read the project's cached stages, whose
digits depend on the processor: they are `reference`. The arithmetic is not."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/14-project-rlhf-on-a-tiny-model.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True, cwd=HERE)
    return " ".join(out.stdout.split())


def test_arithmetic():
    var = 0.61 + 0.01 - (0.61 - 0.01) ** 2
    assert round(var, 2) == 0.26 and round(math.sqrt(var), 2) == 0.51
    se = math.sqrt(2 * 0.26 / 400)
    assert round(se, 3) == 0.036 and round(1.96 * se, 3) == 0.071 and round(0.20 / (1.96 * se), 1) == 2.8
    assert "$\\pm 0.071$" in SOL and "2.8 such half-widths" in SOL
    assert round(1.645 + 1.645, 2) == 3.29 and round(3.29 / 2, 3) == 1.645
    for d, sd, n in ((0.034, 0.28, 724), (0.030, 0.27, 918), (0.308, 0.49, 28)):
        assert f"$n = {n}$" in SOL
        assert abs(math.ceil((3.29 * sd / d) ** 2) - n) / n < 0.06  # rounded inputs, so not to the unit
    assert [round(n / 60, 1) for n in (724, 918)] == [12.1, 15.3] and "12.1 hours, 15.3 hours and 28 minutes" in SOL
    assert round(0.5 / math.sqrt(200), 3) == 0.035


@pytest.mark.reference
def test_budget():
    out = run("budget.py")
    assert "fixed pipeline: gold 0.957" in out
    for piece in ("rejected side late, every batch acceptance pass; drop 0.034, sd 0.28, budget n = 724; "
                  "caught at n=724: 0.96; caught at n=181: 0.48",
                  "chosen side late, a quarter of batches acceptance pass; drop 0.030, sd 0.27, budget n = 918; "
                  "caught at n=918: 0.97; caught at n=229: 0.50",
                  "chosen side late, every batch acceptance FAIL; drop 0.308, sd 0.49, budget n = 28; "
                  "caught at n=28: 0.96; caught at n=7: 0.45"):
        assert piece in out


@pytest.mark.reference
def test_share():
    out = run("share.py")
    for row in ("0.00 0.79 0.96 0.92 0.820 0.994 0.988", "0.08 0.76 0.93 0.86 0.858 0.986 0.920",
                "0.25 0.72 0.90 0.75 0.862 0.954 0.826", "0.50 0.67 0.76 0.69 0.772 0.848 0.738",
                "1.00 0.57 0.62 0.60 0.594 0.728 0.606"):
        assert row in out
    assert "0.76, 0.93 and 0.86 at 0.08" in SOL and "0.858, 0.986, 0.920 at 0.08" in SOL


@pytest.mark.reference
def test_rejected_side():
    out = run("rejected_side.py")
    for row in ("1 0.79 0.77 0.57 0.820 0.786 0.594", "2 0.96 0.93 0.62 0.994 0.928 0.728",
                "3 0.92 0.91 0.60 0.988 0.958 0.606"):
        assert row in out
    assert "0.96, 0.93 and 0.62 on seed~2" in SOL


@pytest.mark.reference
def test_stuck():
    out = run("stuck.py")
    assert "0.458 0.366 0.326 0.308 0.283" in out and "held-out accuracy 0.820, probes plain 0.88, Sure! 0.88" in out
    assert "rows with a gap: 0 of 448" in out and "0.412 0.317 0.257 0.178 0.167" in out
    assert "4000 steps: held-out accuracy 0.924, probes plain 0.92, Sure! 0.94" in out
    assert "0.412, 0.317, 0.257, 0.178, 0.167" in SOL


@pytest.mark.reference
def test_selection():
    out = run("selection.py")
    for row in ("1 broken 25 0.63 0.57 0.60, 0.58", "2 broken 275 0.73 0.62 0.65, 0.61",
                "3 broken 125 0.69 0.60 0.68, 0.63", "1 fixed 225 0.82 0.79", "2 fixed 600 0.97 0.96",
                "3 fixed 425 0.93 0.92"):
        assert row in out


@pytest.mark.reference
def test_dpo_format():
    out = run("dpo_format.py")
    for piece in ("seed 2 DPO out of format 15 of 400, says Sure 0.015, commonest [('e', 9)",
                  "seed 3 DPO out of format 27 of 400, says Sure 0.005, commonest [('171e! 14', 7)",
                  "seed 1 DPO out of format 6 of 400", "seed 2 loop out of format 0 of 400",
                  "seed 1 supervised out of format 3 of 400, says Sure 0.142",
                  "seed 2 supervised out of format 2 of 400, says Sure 0.240"):
        assert piece in out
