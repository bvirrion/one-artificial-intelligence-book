"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import json
import re
import statistics
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest
from lab.quality import wilson

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/04-filtering-and-quality.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def interval(k, n, digits=3):
    return tuple(round(x, digits) for x in wilson(k, n))


def test_exercises():
    f1 = [round(2 * p * r / (p + r), 3) for p, r in ((0.791, 0.756), (0.888, 0.700), (0.929, 0.656))]
    assert f1 == [0.773, 0.783, 0.769]
    sweep = {3.4: (0.756, 104), 3.6: (0.700, 46), 3.8: (0.656, 26), 4.0: (0.606, 21), 4.5: (0.558, 18)}
    cost = {t: 520 - round(r * 520) + 5 * prose for t, (r, prose) in sweep.items()}
    assert cost == {3.4: 647, 3.6: 386, 3.8: 309, 4.0: 310, 4.5: 320} and min(cost, key=cost.get) == 3.8
    assert 23 / 20 == 1.15
    assert unicodedata.category("क") == "Lo" and unicodedata.category("ि") == "Mc"
    assert unicodedata.category("्") == "Mn" and not "ि".isalpha()
    assert 92 - 63 == 29 and round(1.96 ** 2 * 99) == 380


def test_problem():
    assert interval(312, 400) == (0.737, 0.818) and interval(24, 400) == (0.041, 0.088)
    low, high = wilson(312, 400)
    assert round(low * 1.2e6, -3) == 884_000 and round(high * 1.2e6, -3) == 981_000
    k_low, k_high = wilson(24, 400)
    assert round(k_low * 8.8e6, -3) == 358_000 and round(k_high * 8.8e6, -3) == 772_000
    assert round(936_000 / (936_000 + 528_000), 3) == 0.639
    assert round(low * 1.2e6 / (low * 1.2e6 + k_high * 8.8e6), 3) == 0.534
    assert round(high * 1.2e6 / (high * 1.2e6 + k_low * 8.8e6), 3) == 0.733
    assert interval(60, 500) == (0.094, 0.151) and interval(54, 600) == (0.070, 0.116)
    assert interval(40, 1000) == (0.030, 0.054)
    assert next(n for n in range(100, 10_000, 10) if wilson(round(0.04 * n), n)[1] <= 0.05) == 1760
    assert interval(50, 100) == (0.404, 0.596) and interval(4, 500) == (0.003, 0.020)
    q_low, q_high = wilson(88, 400)
    assert interval(88, 400) == (0.182, 0.263)
    assert round(q_low * 1.2e6, -3) == 219_000 and round(q_high * 1.2e6, -3) == 316_000
    assert round(312 / 88, 2) == 3.55 and 30 / 400 * 1.2e6 == 90_000 and round(33 / 312, 3) == 0.106
    assert round(0.22 / 0.78, 3) == 0.282
    assert (round(q_low / (1 - q_low), 3), round(q_high / (1 - q_high), 3)) == (0.223, 0.357)
    r_low, r_high = wilson(33, 345)
    assert interval(33, 345) == (0.069, 0.131) and round(33 / 345, 3) == 0.096
    assert (round(r_low / (1 - r_low), 3), round(r_high / (1 - r_high), 3)) == (0.074, 0.151)
    assert round(274_000 / 936_000, 3) == 0.293


def test_numbers_are_in_the_solutions():
    for s in ("0.773", "0.783", "0.769", "= 309$", "1.15", "$[0.737, 0.818]$", "884\\,000", "981\\,000",
              "358\\,000", "772\\,000", "0.639", "0.534", "0.733", "$[0.094, 0.151]$", "$[0.070, 0.116]$",
              "$[0.030, 0.054]$", "1\\,760", "$[0.404, 0.596]$", "$[0.003, 0.020]$", "$[0.182, 0.263]$",
              "219\\,000", "316\\,000", "3.55", "90\\,000", "0.106", "0.282", "$[0.223, 0.357]$",
              "$[0.069, 0.131]$", "$[0.074, 0.151]$", "0.293", "saves 29", "380"):
        assert s in SOL, s


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


@pytest.mark.reference
def test_exercise_runs():
    out = run("code_route.py")
    assert "code caught 154 of 160, prose sent to code  27 of 2657" in out
    assert "code caught 147 of 160, prose sent to code   8 of 2657" in out
    assert "code caught 159 of 160, prose sent to code  35 of 2657" in out
    out = run("salad.py")
    assert "prose p90   3.20;  salad above it 42/100  spam above it 92/100  parked above it 19/40" in out
    assert "prose p90  13.07;  salad above it 100/100  spam above it 100/100  parked above it 40/40" in out
    out = run("blocklist_context.py")
    assert "9  antiviral drugs attack" in out and "9  drugs attack the" in out
    assert "biology removed  92 of 366   spam, salad, parked removed   4 of 240" in out
    assert "biology removed  63 of 366   spam, salad, parked removed   3 of 240" in out
    out = run("audit_size.py")
    assert "40      1  [0.0044, 0.1288]" in out and "4000     72  [0.0143, 0.0226]" in out
    assert "known to within 1 point: 2750" in out and "shown to be under 1 %: 390" in out
    out = run("terciles.py")
    assert "head   wanted 1113  junk    9" in out and "tail   wanted  663  junk  338" in out
    assert "middle wanted 1039  junk   51" in out
    assert out.count("tail   wanted   15  junk    0") == 1 and "tail   wanted   13  junk    2" in out


@pytest.mark.reference
def test_letters_and_marks_on_the_crawl():
    from lab.runcache import cache_dir
    pages = [json.loads(line) for line in open(cache_dir() / "pretraining-04" / "pages.jsonl", encoding="utf8")]

    def share(label):
        texts = [p["text"] for p in pages if p["label"] == label and p["text"]]
        return round(statistics.median(sum(unicodedata.category(c)[0] in "LM" for c in t) / len(t) for t in texts), 2)

    assert (share("hi"), share("prose"), share("fr"), share("ar")) == (0.74, 0.78, 0.76, 0.76)
