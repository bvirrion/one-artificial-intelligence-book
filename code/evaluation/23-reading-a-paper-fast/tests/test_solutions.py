"""Every numerical answer in the solutions file, recomputed. The scripts are fast, except
rereport.py, which reads chapter 22's cached grid and is `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/23-reading-a-paper-fast.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    assert round(0.9787 * 1985, 2) == 1942.72 and round(0.9665 * 290, 2) == 280.29
    assert round(2 * 97.87 - 99.19, 2) == 96.55
    assert round((2.13 - 0.261) / (0.81 + 0.410), 1) == 1.5
    assert round((2.13 + 0.261) / (0.81 - 0.410), 1) == 6.0
    assert round(0.9237 * 500, 2) == 461.85
    assert f"{100 * 461 / 500:.2f}" == "92.20" and f"{100 * 462 / 500:.2f}" == "92.40"
    assert round(1.96 * math.sqrt(0.9237 * 0.0763 / 500) * 100, 1) == 2.3
    assert round(math.sqrt(5), 1) == 2.2
    for text in ("$2 \\times 97.87 - 99.19 = 96.55$", "$0.9237 \\times 500 = 461.85$",
                 "$0.9787 \\times 1985 = 1942.72$"):
        assert text in SOL, text


def test_scripts():
    out = run("sd_or_se.py")
    for text in ("digits sd of 5 [+0.90, +1.74] se of 5 [+0.39, +2.25] sd of 3 [+0.65, +1.99]",
                 "wine sd of 5 [-1.10, +1.98] se of 5 [-3.00, +3.88] sd of 3 [-2.05, +2.93]",
                 "se of 5 [-99.44, +128.24] sd of 3 [-68.81, +97.61]"):
        assert text in out, text
    out = run("grim_power.py")
    for text in ("58 items: 1 seed(s) 0.6% 5 seed(s) 3.0%", "397 items: 1 seed(s) 4.0% 5 seed(s) 19.9%",
                 "1000 items: 1 seed(s) 10.1% 5 seed(s) 50.0%", "10000 items: 1 seed(s) 100.0%"):
        assert text in out, text
    out = run("typos.py")
    for text in ("digits 397 x 5: 63.6% of 7165", "wine 58 x 5: 74.9% of 1045",
                 "addition 300 x 5: 37.0% of 5401"):
        assert text in out, text
    out = run("real_more.py")
    for text in ("mean of parts 66.84 for 66.9, dirty 85.7%", "dirty 28.6%, text 29%",
                 "mean of parts 88.60 for 88.6, dirty 60.1%, text 45%"):
        assert text in out, text
    assert out.count("fits True, adds True") == 5
    out = run("weekend.py")
    for text in ("fictional paper: 6 flags", "a 1.32-point gain drawn 1.96 times as tall",
                 "GPT-2 Winograd: fits True; GPT-3 Winograd rows: fit True, parts add True",
                 "dirty - clean: +4.0 points, 95% interval [-3.9, +11.9]"):
        assert text in out, text
    for text in ("63.6\\% of 7,165", "$+4.0$ points, 95\\% interval $-3.9$ to $+11.9$", "Six."):
        assert text in SOL, text


@pytest.mark.reference
def test_rereport():
    out = run("rereport.py")
    for text in ("digits printed 97.87 0.21 | 99.19 0.33 rebuilt 97.78 0.21 | 99.19 0.33",
                 "wine printed 96.21 0.77 | 96.65 1.22 rebuilt 96.21 0.77 | 96.55 1.22",
                 "equal budget, tuned on validation: 97.78 | 98.29, gain +0.50",
                 "gain -0.34", "gain -4.73"):
        assert text in out, text
