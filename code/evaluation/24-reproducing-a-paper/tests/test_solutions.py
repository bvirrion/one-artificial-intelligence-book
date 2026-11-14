"""Every numerical answer in the solutions file, recomputed. The scripts read the cached
family (fifteen training runs, a few minutes cold; more_seeds.py fifteen more), so all but
the hand answers are `reference`."""
import math
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/24-reproducing-a-paper.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    ys = [0, 0.003, 0.152, 0.755, 0.438]
    med = statistics.median((b - a) ** 2 for a, b in zip(ys, ys[1:], strict=False))
    assert round(med, 4) == 0.0613 and round(0.755 / math.sqrt(med), 2) == 3.05
    assert round(0.603 / 0.755, 2) == 0.80
    assert round(87 / 30000 * 1200, 2) == 3.48 and round(math.exp(-3.48), 3) == 0.031
    assert (round(400 * 23 / 10000, 2), round(400 * 10 / 10000, 2)) == (0.92, 0.40)
    for text in ("$0.603/0.755 = 0.80$", "$0.755/\\sqrt{0.0613} = 3.05$", "$e^{-3.48} = 0.031$"):
        assert text in SOL, text


@pytest.mark.reference
def test_scripts():
    out = run("math_model.py")
    for text in ("L 5: accuracy 0.082 -> 0.800, emergence score 6.68",
                 "L 5: accuracy 0.000 -> 0.411, emergence score 7.82",
                 "edit distance 4.32 -> 0.81, score 6.52", "emergence score 6.61"):
        assert text in out, text
    out = run("seeds_too.py")
    for text in ("exact sums only [0.44, 0.54] seeds and sums [0.40, 0.87]",
                 "edit sums only [0.77, 0.83] seeds and sums [0.47, 0.93]",
                 "R1 False, R2 False, claim A not"):
        assert text in out, text
    out = run("length.py")
    for text in ("4-digit answer: 168, with 5: 232",
                 "width 32 L=4: exact 0.129, p^L 0.289 L=5: exact 0.073, p^L 0.284",
                 "width 64 L=4: exact 0.038, p^L 0.107 L=5: exact 0.760, p^L 0.758"):
        assert text in out, text
    out = run("margins.py")
    assert "1-digit tokens: passes at margins [0.6]" in out and "smallest 0.2" in out
    out = run("more_seeds.py")
    for text in ("exact match by width: 0.002 0.020 0.083 0.184 0.426",
                 "six seeds: claim A partly", "{'reproduced': 1, 'partly': 5, 'not': 0}"):
        assert text in out, text
    out = run("weekend.py")
    for text in ("claim A, registered not", "3-digit tokens and threshold 0.4 partly",
                 "claim A, seed 3 reproduced", "on 10,000 [23, 10, 54]"):
        assert text in out, text
