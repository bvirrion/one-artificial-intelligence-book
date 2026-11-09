"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.crawl import luhn_ok

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/08-privacy-and-contamination-in-the-corpus.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
Z = 1.959964


def wilson(k, n, z=Z):
    centre, half = (k + z * z / 2) / (n + z * z), z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return centre - half, centre + half


def digit_sum_of_double(d):
    return sum(divmod(2 * d, 10))


def test_luhn():
    body = "000044172280913"
    assert [c for c in "0123456789" if luhn_ok(body + c)] == ["0"]
    doubled = [int(x) for x in body[::-1][0::2]]
    others = [int(x) for x in body[::-1][1::2]]
    assert doubled == [3, 9, 8, 2, 1, 4, 0, 0] and [digit_sum_of_double(d) for d in doubled] == [6, 9, 7, 4, 2, 8, 0, 0]
    assert sum(map(digit_sum_of_double, doubled)) == 36 and others == [1, 0, 2, 7, 4, 0, 0] and sum(others) == 14
    assert sorted(digit_sum_of_double(d) for d in range(10)) == list(range(10))
    number = body + "0"
    for i in range(16):
        for d in "0123456789":
            if d != number[i]:
                assert not luhn_ok(number[:i] + d + number[i + 1:])
    missed = {(a, b) for a in range(10) for b in range(10) if a != b
              and (digit_sum_of_double(a) + b) % 10 == (a + digit_sum_of_double(b)) % 10}
    assert missed == {(0, 9), (9, 0)} and round(78 / 10, 1) == 7.8


def test_exercises():
    assert 78 + 67 == 145 and round(1.96 ** 2 * 0.3 * 0.7 / 0.02 ** 2) == 2017 and round(1.96 ** 2 * 0.25 / 0.02 ** 2) == 2401
    assert len("q: what is 65 + 75? a: 140".split()) == 8 and round(2 / 6, 2) == 0.33
    line = "Thanks to the Monte Carlo team at New York University for the data; questions to v."
    assert line.index("questions to v.") + len("questions to ") - line.index("Monte Carlo") - len("Monte Carlo") == 56
    assert line.index("questions to v.") + len("questions to ") - line.index("New York") - len("New York") == 39


def test_problem():
    p, r = 388 / 400, 203 / 214
    assert round(p, 2) == 0.97 and round(r, 4) == 0.9486 and round(3_100_000 * p * (1 - r) / r) == 162_941
    p2, r2 = 352 / 400, 104 / 131
    assert round(p2, 2) == 0.88 and round(r2, 4) == 0.7939 and round(1_200_000 * p2 * (1 - r2) / r2) == 274_154
    assert round(r, 2) == 0.95 and round(r2, 2) == 0.79
    (plo, phi), (rlo, rhi) = wilson(388, 400), wilson(203, 214)
    assert [round(x, 3) for x in (plo, phi, rlo, rhi)] == [0.948, 0.983, 0.910, 0.971]
    (plo2, phi2), (rlo2, rhi2) = wilson(352, 400), wilson(104, 131)
    assert [round(x, 3) for x in (plo2, phi2, rlo2, rhi2)] == [0.844, 0.908, 0.717, 0.854]
    assert round(3_100_000 * phi * (1 - rlo) / rlo) == 300_144 and round(1_200_000 * phi2 * (1 - rlo2) / rlo2) == 430_765
    assert round(3_100_000 * plo * (1 - rhi) / rhi) == 87_615 and round(1_200_000 * plo2 * (1 - rhi2) / rhi2) == 172_821
    assert round((1 - rhi) / rhi, 3) == 0.030 and round((1 - rlo) / rlo, 3) == 0.099
    assert 96 - 31 == 65 and 65 / 2000 == 0.0325 and round(0.0325 * 1.6e9) == 52_000_000
    lo, hi = 65 - 1.96 * math.sqrt(65), 65 + 1.96 * math.sqrt(65)
    assert round(lo / 2000 * 1.6e9 / 1e6) == 39 and round(hi / 2000 * 1.6e9 / 1e6) == 65
    assert round(31 / 96, 2) == 0.32 and [round(x, 2) for x in wilson(31, 96)] == [0.24, 0.42]
    assert 760 / 1000 == 0.76


def test_numbers_are_in_the_solutions():
    for s in ("\\texttt{0000 4417 2280 9130}", "total 36", "total 14", "$50 + c$", "7.8 of the 78", "$2/6 = 0.33$",
              "at 20, 145 of the 996", "18 characters", "19, the 145 found", "29 to 34", "56 characters", "39 after",
              "2\\,811 distinct paragraphs and 100 pages in 48 clusters", "1\\,880 paragraphs, the commonest 91 times",
              "135 pages in 49 clusters", "2\\,854 paragraphs, the commonest 49 times as before",
              "94 pages in 45 clusters", "3\\,242 detections with a true precision of 0.307", "0.28 to 0.35",
              "0.219 to 0.396 for 30 right", "95.4\\,\\%", "= 2\\,017$", "2\\,401", "3 of the 10 reworded items",
              "136 of the 250", "find 9 of the 10 reworded items, and flag 180", "finds 6 and flags 159",
              "finds 3 and flags 67", "it finds 760", "= 162\\,941$", "= 274\\,154$", "0.948 to 0.983", "0.910 to 0.971",
              "0.844 to 0.908 and 0.717 to 0.854", "= 300\\,144$", "= 430\\,765$", "87\\,615 and 172\\,821",
              "from 0.030 to 0.099", "2.906 nats per token at one copy, 2.169 at ten, 1.167 at a hundred and 0.084",
              "against 2.779", "have 1.640", "0.497 at one copy", "0.649 at ten, 0.899 at a hundred and 0.999",
              "0.832 for the reworded items", "= 52$ million", "between about 39 and 65 million", "$31/96 = 0.32$, 0.24 to 0.42"):
        assert s in SOL, s


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_runs():
    out = run("reach.py")
    for row in ("     0      0      0     996      0.000   0.000", "    20    145      0     851      1.000   0.146",
                "    40    996      0       0      1.000   1.000", "   320    996      0       0      1.000   1.000"):
        assert row in out, row
    out = run("surrogates.py")
    assert "as written: 48 clusters, 100 pages in them; 2,811 distinct paragraphs, the commonest 49 times" in out
    assert "placeholders: 49 clusters, 135 pages in them; 1,880 distinct paragraphs, the commonest 91 times" in out
    assert "surrogates: 45 clusters, 94 pages in them; 2,854 distinct paragraphs, the commonest 49 times" in out
    out = run("audit_sample.py")
    assert "name detections: 3,242; true precision 0.307" in out and "contain the true precision: 0.954" in out
    assert "30 right, estimate 0.30, 95 % interval 0.219 to 0.396" in out
    out = run("overlap_sweep.py")
    for row in ("  8  3   0.5          40/40      3/10       136/250", " 13  3   0.5          40/40      3/10       136/250",
                "  5  3   0.5          40/40      3/10       136/250", "  8  2   0.5          40/40      9/10       180/250",
                "  8  3   0.3          40/40      6/10       159/250", "  8  3   0.8          40/40      3/10        67/250"):
        assert row in out, row
    out = run("audit.py")
    assert "recall over every part of every form: 760 of 1000 = 0.760" in out
    assert "e-mail with [at], [dot]      0       0      -" in out and "phone in words     40      40      0" in out


@pytest.mark.reference
def test_exercise_training_run():
    out = run("membership.py")
    for row in (" word for word, 1 copies   10             2.906", "word for word, 1,000 copies   10             0.084",
                "  reworded, 1,000 copies   10             1.640", "            never leaked  250             2.779",
                "(100 copies) has a lower loss than a never-leaked one: 0.899",
                "a reworded item (1,000 copies) has a lower loss than a never-leaked one: 0.832"):
        assert row in out, row
