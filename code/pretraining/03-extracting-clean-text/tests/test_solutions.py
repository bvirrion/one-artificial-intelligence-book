"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/03-extracting-clean-text.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def test_exercises():
    f1 = [round(2 * p * r / (p + r), 3) for p, r in ((0.731, 0.905), (0.735, 0.926), (0.934, 0.903))]
    assert f1 == [0.809, 0.820, 0.918]
    assert "”".encode() == b"\xe2\x80\x9d" and len(bytes(range(128, 256)).decode("cp1252", "ignore")) == 123
    assert round(14 / 1000 * 9, 3) == 0.126 and round(0.278 * 9, 1) == 2.5
    assert 12274 + 12131 == 24405


def test_problem():
    lost_words = 0.03 * 80_000 + 0.9 * 16_000
    lost_pairs = 0.01 * 1_600_000 + 0.15 * 180_000 + 0.06 * 80_000 + 0.9 * 16_000
    assert (lost_words, lost_pairs) == (16_800, 62_200)
    assert 1 - lost_words / 2e6 == 0.9916 and round(1 - lost_pairs / 2e6, 4) == 0.9689
    boiler, gold = 0.18 * 1_600_000 * 1.3, (2e6 - lost_words) * 1.3
    assert round(boiler) == 374_400 and round(gold) == 2_578_160 and round(gold + boiler) == 2_952_560
    assert round(100 * boiler / (gold + boiler), 1) == 12.7 and round(gold / (gold + boiler), 3) == 0.873
    gold2 = (2e6 - lost_words - 48_000) * 1.3
    assert round(gold2) == 2_515_760 and round(gold2 / (gold2 + boiler / 10), 3) == 0.985
    assert round(100 * boiler / 10 / (gold2 + boiler / 10), 2) == 1.47 and 1 - 64_800 / 2e6 == 0.9676
    assert round(100 * boiler / 2.6e6, 1) == 14.4 and 8 / 1000 * 2e9 == 16e6


def test_numbers_are_in_the_solutions():
    for s in ("0.809", "0.820", "0.918", "0.126", "24\\,405", "0.9916", "0.9689", "374\\,400", "0.873", "0.985",
              "14.4\\,\\%", "= 16$ million"):
        assert s in SOL, s


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_runs():
    out = run("double_mojibake.py")
    assert "53 -> 64 characters, 1 repairs" in out and "53 -> 140 characters, 3 repairs" in out
    assert all(line.endswith(" 0") for line in out.splitlines()[4:])
    out = run("compound_hyphen.py")
    assert "91 lines end" in out and "2 lose it: ['electron-volt', 'hundred-fold']" in out
    out = run("link_density_bins.py")
    assert "(0.9, 1.0]        1395     26165                572" in out
    out = run("mojibake_detector.py")
    assert out.count("found 152 of 202 planted, 0 false alarms") == 2 and "True" not in out


@pytest.mark.reference
@pytest.mark.skipif(not shutil.which("pdftotext"), reason="Poppler's pdftotext is not installed")
def test_pdftotext_run():
    out = run("pdftotext_compare.py")
    assert "-layout          0.967       0.842            0.075" in out
