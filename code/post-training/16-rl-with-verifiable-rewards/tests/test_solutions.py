"""Every numerical answer in the solutions file, recomputed. The scripts read cached runs, whose digits depend on
the processor: they are `reference`. The arithmetic is not; cost.py prints laptop timings and is checked loosely."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/16-rl-with-verifiable-rewards.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True, cwd=HERE)
    return " ".join(out.stdout.split())


def no_signal(p, k=4):
    return p**k + (1 - p) ** k


def test_arithmetic():
    assert round(no_signal(0.713), 3) == 0.265 and round(16 * no_signal(0.713), 1) == 4.2
    assert round(no_signal(0.945), 4) == 0.7975 and round(16 * no_signal(0.945), 1) == 12.8
    assert round(16 * no_signal(0.767), 1) == 5.6 and round(2 * 0.713 * 0.287, 2) == 0.41
    assert 64 * sum(8 + t for t in range(30)) == 43_200 and 32 * 64 == 2048
    assert round(math.sqrt(0.74 * 0.26 / 35), 2) == 0.07
    for text in ("$0.258 + 0.007 = 0.265$", "about 4.2 sums of 16", "about 12.8 of 16", "which gives 5.6", "43\\,200",
                 "0.41 at $p = 0.713$", "\\approx 0.07$"):
        assert text in SOL, text


def test_replicator_algebra():
    k, s, aw, ad = 4, 0.3, 0.9, 0.5
    mean = s * aw + (1 - s) * ad
    adv_w = aw - (aw + (k - 1) * mean) / k
    adv_d = ad - (ad + (k - 1) * mean) / k
    assert math.isclose(adv_w, (k - 1) / k * (1 - s) * (aw - ad)) and math.isclose(adv_d, -(k - 1) / k * s * (aw - ad))
    grad = s * (1 - s) * adv_w - (1 - s) * s * adv_d
    assert math.isclose(grad, (k - 1) / k * s * (1 - s) * (aw - ad))


def test_cost():
    out = run("cost.py")
    sample, grade, step = (float(x) for x in re.search(r"sampling (\d+) ms, grading ([\d.]+) ms, gradient step (\d+)",
                                                       out).groups())
    assert sample / (sample + step) > 0.7 and grade < 2 and "about seven eighths of the cost" in SOL


@pytest.mark.reference
def test_group_size():
    out = run("group_size.py")
    for row in ("k 2, 32 sums: score after 50 0.757 0.897 0.922, after 200 0.863 0.953 0.968",
                "k 4, 16 sums: score after 50 0.795 0.912 0.945, after 200 0.870 0.955 0.973",
                "k 8, 8 sums: score after 50 0.757 0.858 0.932, after 200 0.838 0.940 0.955"):
        assert row in out
    assert "0.897 for 32 sums of 2, 0.912 for 16 of 4 and 0.858 for 8 of 8; after 200, 0.953, 0.955 and 0.940" in SOL


@pytest.mark.reference
def test_lr():
    out = run("lr.py")
    assert "lr 0.0001: score after 20 0.578 0.655 0.830, after 50 0.725 0.848 0.932, after 200 0.875 0.955 0.968" in out
    assert "lr 0.001: score after 20 0.410 0.620 0.652, after 50 0.507 0.693 0.695, after 200 0.510 0.797 0.805" in out
    assert "worked share after 50 0.995 0.998 1.000" in out
    assert "0.507 to 0.695 there and 0.510 to 0.805 after 200" in SOL


@pytest.mark.reference
def test_no_baseline_and_partial():
    out = run("no_baseline.py")
    assert "no baseline: score after 20 0.740 0.870 0.915, after 200 0.925 0.988 0.990" in out
    assert "partial credit: score after 20 0.675 0.840 0.877, after 200 0.830 0.958 0.970" in out
    assert "0.925, 0.988 and 0.990 against 0.870, 0.955 and 0.973" in SOL and "0.830 to 0.970 (median 0.958" in SOL


@pytest.mark.reference
def test_drift():
    out = run("drift.py")
    for row in ("update 20: share 0.78, direct 0.71 of 89, worked 0.81 of 311, gap +0.10",
                "update 160: share 0.91, direct 0.74 of 35, worked 0.85 of 365, gap +0.11",
                "update 200: share 0.73, direct 0.85 of 109, worked 0.83 of 291, gap -0.03"):
        assert row in out


@pytest.mark.reference
def test_sloppy_long():
    out = run("sloppy_long.py")
    shares = [float(x) for x in re.findall(r"share ([\d.]+)", out)]
    assert len(shares) == 13 and max(shares[1:]) == 0.21 and min(shares[1:]) == 0.14
    assert "update 50: share 0.15, direct 0.86, worked 0.85" in out and "update 600: share 0.21, direct 0.96, worked 0.96, score 0.960" in out


@pytest.mark.reference
def test_replicator():
    out = run("replicator.py")
    assert "c = 2.70 per ten updates" in out and "c = 2.70" in SOL
    names = ("3 digits", "2 digits", "4 digits", "2 digits, sloppy", "3 digits, 3000 SFT", "units digit task")
    errors = {(n, s): float(re.search(rf"{n}, seed {s}: share at 0 .*?largest error ([\d.]+)", out).group(1))
              for n in names for s in (1, 2, 3)}
    assert [errors[("3 digits", s)] for s in (1, 2, 3)] == [0.04, 0.01, 0.12]
    assert errors[("3 digits, 3000 SFT", 1)] == 0.42 and errors[("4 digits", 1)] == 0.26
    assert max(errors[("2 digits, sloppy", s)] for s in (1, 2, 3)) == 0.36
    assert "at 200 predicted 0.76, measured 0.36" in out
    assert [re.search(rf"units digit task, seed {s}: .*?at 200 predicted ([\d.]+), measured ([\d.]+)", out).groups()
            for s in (1, 2, 3)] == [("0.89", "0.50"), ("0.95", "0.84"), ("0.93", "0.73")]
