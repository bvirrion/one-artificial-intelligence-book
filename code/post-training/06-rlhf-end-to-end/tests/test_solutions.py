"""Every numerical answer in the solutions file, recomputed. The scripts train pocket models or read the run cache,
and their digits depend on the processor: all are `reference`, except the arithmetic."""
import re
import subprocess
import sys
from math import comb
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/06-rlhf-end-to-end.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_arithmetic():
    tie = 0.62 ** 2 + 0.37 ** 2 + 0.01 ** 2
    assert round(tie, 3) == 0.521 and round(1 - tie, 3) == 0.479 and round(2 / (1 - tie), 2) == 4.18
    assert "= 0.521" in SOL and "$2/0.479 = 4.18$" in SOL
    assert (33_000 * 3, 33_000 * 8) == (99_000, 264_000) and (99_000 / 60, 264_000 / 60) == (1650, 4400)
    assert (round(1650 / 40), round(4400 / 40)) == (41, 110) and (comb(4, 2), comb(9, 2)) == (6, 36)
    assert "1\\,650 to 4\\,400 person-hours, 41 to 110 hours" in SOL and "6 to 36" in SOL
    assert round(6.4 / 2500 * 1000) == 3 and "about 3 milliseconds" in SOL
    assert round(0.16 / (17.2 / 60), 2) == 0.56 and round(0.17 / (24.1 / 60), 2) == 0.42
    assert round(0.9 * 0.1 / 20, 4) == 0.0045 and round((0.9 * 0.1 / 20) ** 0.5, 2) == 0.07
    assert round(0.946 - 0.874, 2) == 0.07 and round(0.88 - 0.76, 2) == 0.12
    assert round(24.6 / 18.5, 2) == 1.33 and "1.33, is $4/3$" in SOL


@pytest.mark.reference
def test_count_pairs():
    out = run("count_pairs.py")
    assert "100 distinct prompts, 38 well-formed replies to each" in out
    assert "10692 replies drawn for 2500 decided pairs: 4.28 replies per pair" in out
    assert "10\\,692 replies for 2\\,500 decided pairs, 4.28 replies a pair" in SOL


@pytest.mark.reference
def test_noisy_rm():
    out = run("noisy_rm.py")
    assert "held-out choices that agree with gold: 0.722" in out
    assert "noise 0.3: training 0.683, held out against the noisy choices 0.648, against gold 0.874" in out
    assert "0.683 on the training choices, 0.648 on the held-out choices and 0.874 against gold" in SOL
    assert "only 0.722 of the 500" in SOL


@pytest.mark.reference
def test_rm_seeds():
    out = run("rm_seeds.py")
    for line in ("   1                   0.928                     0.15", "   2                   0.946                     0.24",
                 "   3                   0.942                     0.33"):
        assert line in out
    assert "0.928, 0.946 and 0.942" in SOL and "0.15, 0.24 and 0.33" in SOL


@pytest.mark.reference
def test_baseline_cosine():
    out = run("baseline_cosine.py")
    assert "baseline True : mean cosine between batches 0.577, mean norm 18.5" in out
    assert "baseline False: mean cosine between batches 0.619, mean norm 24.6" in out
    assert "same batch: mean 0.884" in out and "two mean gradients: 0.993" in out
    assert "0.577 with the baseline and 0.619 without; mean norms 18.5 and 24.6" in SOL
    assert "cosine of 0.884, and the two mean gradients 0.993" in SOL


@pytest.mark.reference
def test_held_size():
    out = run("held_size.py")
    for n in (20, 50, 200):
        assert f"held-out set of {n:3d}: stops at step  50, test gold there 0.88" in out
    assert "  25      0.85      0.80      0.84   0.83" in out and "  75      0.80      0.90      0.84   0.84" in out
    assert " 100      0.85      0.82      0.73   0.76" in out
    assert "All three sets stop at step 50, where the test gold is 0.88" in SOL and "0.83 at step 25 and 0.84" in SOL


@pytest.mark.reference
def test_no_signal():
    out = run("no_signal.py")
    assert "seed 1: held-out pair accuracy 0.906; probes right 1.66, Sure! right 1.48" in out
    assert "seed 2: held-out pair accuracy 0.960; probes right 8.51, Sure! right 8.22" in out
    assert "seed 3: held-out pair accuracy 0.904; probes right 7.12, Sure! right 6.91" in out
    assert "  gold  0.64  0.77  0.81  0.87  0.85  0.89  0.85" in out
    assert "  gold  0.58  0.54  0.51  0.52  0.50  0.50  0.48" in out and "  gold  0.61  0.55  0.54  0.52  0.46  0.50  0.46" in out
    sure_end = [float(line.split()[-1]) for line in out.splitlines() if line.startswith("  sure")]
    assert (min(sure_end), max(sure_end)) == (0.00, 0.15) and "0.00 to 0.15 by step 300" in SOL
    assert "(1.48 against 1.66, 8.22 against 8.51, 6.91 against 7.12)" in SOL and "0.906, 0.960 and 0.904" in SOL
    assert "from 0.58 to 0.48 and from 0.61 to 0.46" in SOL and "from 0.64 to 0.89 at step 250 and is 0.85" in SOL


@pytest.mark.reference
def test_sign_alarm():
    out = run("sign_alarm.py")
    assert out.count("None") == 3 and out.count("          25") == 3
    for line in ("   1    -1           25         2.26  -2.66", "   2    -1           25         1.48  -2.43",
                 "   3    -1           25         0.47  -5.63"):
        assert line in out
    assert "$-2.66$, $-2.43$ and $-5.63$ against 2.26, 1.48 and 0.47" in SOL


@pytest.mark.reference
def test_sure_stop():
    out = run("sure_stop.py")
    for line in ("   1                   25 0.60               100  0.42                50  0.59            0.59",
                 "   2                   50 0.88                75  0.84                50  0.88            0.88",
                 "   3                   75 0.74                75  0.74                50  0.58            0.58"):
        assert line in out
    assert "stops at 100, 75 and 75 with 0.42, 0.84 and 0.74" in SOL and "with 0.59, 0.88 and 0.58" in SOL


@pytest.mark.reference
def test_marginal_gold():
    out = run("marginal_gold.py")
    rows = {
        "chapter's sizes": "0.61          0.74   0.12   -0.00  0.27  0.12",
        "SFT 500 steps": "0.45          0.57   0.07    0.00  0.17  0.07",
        "SFT 2000 steps": "0.66          0.90   0.24    0.24  0.23  0.29",
        "500 pairs": "0.61          0.80   0.19    0.31  0.19  0.00",
        "1000 pairs": "0.61          0.77   0.16    0.20  0.16  0.13",
        "4000 pairs": "0.61          0.83   0.21    0.00  0.21  0.26",
        "RM 1000 steps": "0.61          0.75   0.15    0.15  0.16  0.00",
        "RM 4000 steps": "0.61          0.91   0.29    0.21  0.29  0.30",
    }
    for name, cells in rows.items():
        assert re.search(re.escape(name) + r"\s+" + re.escape(cells), out), name
    assert "RM 4\\,000 steps & 0.61 & 0.91 & 0.29 & 0.21, 0.29, 0.30" in SOL


@pytest.mark.reference
def test_combined():
    out = run("combined.py")
    assert "gain: lowest 0.24, median 0.25, highest 0.30" in out and "stopped gold: lowest 0.90, median 0.92, highest 0.95" in out
    assert "The gains are 0.24, 0.25 and 0.30" in SOL and "the stopped gold 0.90, 0.92 and 0.95" in SOL


def test_stage_costs_structure():
    """Timings are not digits to check; the solution says they are one machine's."""
    assert "17.2 seconds for 1\\,000 supervised steps, 6.4 seconds for 2\\,500 pairs, 24.1 seconds" in SOL
    assert "your machine will differ" in SOL
