"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.dedup import s_curve

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/05-deduplication.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def fewest_bands(t, r, delta=0.01):
    return math.ceil(math.log(delta) / math.log(1 - t**r))


def test_exercises():
    assert round((276 - 20) / (276 + 20), 3) == 0.865 and 256 / 296 == pytest.approx(0.8649, abs=1e-4)
    assert round((296 - 8) / (296 + 8), 3) == 0.947 and round((296 - 20) / (296 + 20), 3) == 0.873
    assert round(296 * 0.2 / 9, 1) == 6.6 and round(261 / 331, 3) == 0.789 and (296 - 30) / (296 + 30) > 0.8
    assert round(s_curve(0.8, 32, 4), 4) == 1.0 and round(s_curve(0.5, 32, 4), 3) == 0.873
    assert round(s_curve(0.3, 32, 4), 3) == 0.229 and round(s_curve(0.8, 450, 20), 4) == 0.9946
    assert round(s_curve(0.5, 450, 20), 5) == 0.00043 and round((1 / 450) ** (1 / 20), 3) == 0.737
    assert round((1 / 32) ** (1 / 4), 2) == 0.42 and round(s_curve(0.8, 8, 16), 2) == 0.20
    assert round(3750 * 3749 / 2 / 1e6) == 7
    assert [fewest_bands(0.8, r) for r in (2, 4, 6, 8, 10)] == [5, 9, 16, 26, 41]
    assert 695 - 651 == 44 and round(s_curve(0.5, 16, 6), 4) == 0.2227


def test_problem():
    assert round((3 / 127) ** 0.25, 3) == 0.392 and round((7 / 127) ** (1 / 8), 3) == 0.696
    assert round((1 / 16) ** (1 / 8), 3) == 0.707
    bands = [fewest_bands(0.8, r) for r in range(2, 9)]
    assert bands == [5, 7, 9, 12, 16, 20, 26] and [b * r for b, r in zip(bands, range(2, 9), strict=True)] == [
        10, 21, 36, 60, 96, 140, 208]
    assert [round(s_curve(0.5, b, r), 3) for b, r in zip(bands[:5], range(2, 7), strict=True)] == [
        0.763, 0.607, 0.441, 0.317, 0.223]
    assert round(s_curve(0.8, 16, 6), 4) == 0.9923 and round(s_curve(0.3, 16, 6), 4) == 0.0116
    assert 96 * 4 == 384 and 128 * 4 == 512 and 9000 * 4 == 36_000 and 16 * 16 == 256 and 256 / 32 == 8
    clusters = 0.03e9 / 4 * 6
    assert clusters == 4.5e7 and 1 - s_curve(0.9, 16, 6) < 6e-6
    neighbours = 1e9 * 20 / 2 * s_curve(0.3, 16, 6)
    assert round(neighbours / 1e8, 2) == 1.16 and round((clusters + neighbours) * 30e-6 / 3600, 1) == 1.3
    wide = 1e10 * s_curve(0.3, 32, 4)
    assert round(wide / 1e9, 2) == 2.29 and round((clusters + wide) / 1e9, 2) == 2.34
    assert round((clusters + wide) * 30e-6 / 3600, 1) == 19.5 and round(1 - s_curve(0.8, 16, 6), 4) == 0.0077
    assert round(1e9 * 0.4e-3 / 3600, -1) == 110
    pairs = 250_933 * 250_932 // 2
    assert round(pairs / 1e10, 2) == 3.15 and round(pairs * 30e-6 / 3600) == 262 and round(pairs * 30e-6 / 86400) == 11
    assert round(0.4**6, 3) == 0.004
    assert round(s_curve(0.9, 40, 20), 4) == 0.9944 and round(s_curve(0.8, 40, 20), 3) == 0.371
    assert round((1 / 40) ** (1 / 20), 3) == 0.832


def test_numbers_are_in_the_solutions():
    for s in ("256/296 = 0.865", "$J = 0.947$ rather than 0.873", "296 \\times 0.2/9 = 6.6", "261/331 = 0.789",
              "0.9946", "0.00043", "0.737", "0.20$ per pair", "5, 7, 9, 12, 16, 20 and 26", "10, 21, 36, 60, 96, 140 and 208",
              "0.763, 0.607, 0.441, 0.317, 0.223", "0.9923", "0.0116", "384\\,GB", "512\\,GB", "36\\,TB",
              "256\\,GB", "8 machines", "$1.16 \\times 10^8$", "1.3 core-hours", "2.29 \\times 10^9",
              "19.5 core-hours", "0.77\\,\\%", "3.15 \\times 10^{10}", "262 hours", "250\\,932", "0.9944",
              "0.371", "0.832", "(3/127)^{1/4} = 0.392", "(7/127)^{1/8} = 0.696", "0.4^6 = 0.004"):
        assert s in SOL, s


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_runs():
    out = run("keep_which.py")
    assert "427 clusters, 424 of them hold an original page" in out
    assert "first in crawl order   keeps the original in 221 of 424" in out
    assert "shortest URL           keeps the original in 48 of 424" in out
    assert "longest text           keeps the original in 212 of 424" in out
    assert "shortest text          keeps the original in 213 of 424" in out
    out = run("line_dedup.py")
    assert "prose                   2492           15.3%            2.3%            0.3%" in out
    assert "planted copies           478           81.2%           17.4%            0.4%" in out
    assert "code                     160            5.6%            4.3%            2.8%" in out
    assert "junk and other pages     620           18.2%           14.4%            3.3%" in out
    out = run("design_bands.py")
    assert "604 designs" in out and "      16 x 6      96   0.9923   0.2227   0.0116         695" in out
    assert "       5 x 2      10   0.9940   0.7627   0.3760        1499" in out
    assert "       9 x 4      36   0.9913   0.4406   0.0706        1020" in out
    assert "      26 x 8     208   0.9916   0.0968   0.0017         651" in out
    assert "      32 x 4     128   1.0000   0.8732   0.2291        1173" in out
    out = run("sparse_pairs.py")
    assert "1,187,335 shingles stored; 54,070 pairs share at least one shingle; 534 pairs have Jaccard >= 0.8" in out
    assert "32 bands of 4: 534 of the 534 pairs found; 20 more" in out
    assert "16 bands of 8: 530 of the 534" in out and "8 bands of 16: 469 of the 534" in out
    out = run("book_paragraphs.py")
    assert "21,190 paragraphs of 20 words or more; 0 exact copies" in out
    assert "threshold 0.6: 0 clusters" in out and "threshold 0.4: 1 clusters" in out and "Jaccard 0.514" in out
    out = run("second_crawl.py")
    assert "seed 0, 4000 pages      3750             478         600      0.958   0.885" in out
    assert "seed 1, 5000 pages      4603             662         898      0.910   0.845" in out
