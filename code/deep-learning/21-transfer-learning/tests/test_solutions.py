"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "21-transfer-learning"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_counts():
    text = run("counts.py")
    assert "head only: 325; last stage and head: 58053; everything: 77429" in text
    assert "batch-norm running statistics (not parameters): 672" in text
    assert 64 * 5 + 5 == 325
    assert 32 * 64 * 9 + 64 * 64 * 9 == 55_296 and 55_296 + 32 * 64 + 3 * 2 * 64 + 325 == 58_053
    assert "$64 \\times 5 + 5 = 325$" in SOL and "58\\,053" in SOL and "77\\,429" in SOL and "672" in SOL
    assert round(100 * 325 / 77_429, 2) == 0.42 and round(100 * 58_053 / 77_429) == 75
    assert 77_429 - 325 + 672 + 9 == 77_785  # the saved state dict of s02: parameters, statistics, counters


def test_exercise_2_momentum():
    text = run("bn_momentum.py")
    for k, share in ((7, "0.478"), (32, "0.0343"), (320, "2.28e-15")):
        assert f"after {k:3d} batches the source's share is {share}" in text
    assert "half gone after 6.58 batches" in text
    assert round(math.log(0.5) / math.log(0.9), 2) == 6.58 and 320 == 10 * math.ceil(1000 / 32)
    assert "$2.28\\times10^{-15}$" in SOL and "6.58" in SOL


def test_exercise_3_strict():
    text = run("strict.py")
    assert ("size mismatch for 8.bias: copying a param with shape torch.Size([5]) from checkpoint, the shape in"
            " current model is torch.Size([3]).") in text
    assert "after dropping mismatched shapes: missing ['8.weight', '8.bias'], unexpected []" in text
    assert "loaded equal: True" in text
    assert "size mismatch for 8.bias" in SOL


def curve():
    import csv
    with (ROOT / f"figdata/deep-learning/{NAME}/curve.csv").open(encoding="utf8") as f:
        return {int(row["n"]): {k: float(v) for k, v in row.items() if k != "n"} for row in csv.DictReader(f)}


def test_problem_part_ii():
    rows = curve()
    best = {n: max(r["scratch_300"], r["scratch_1000"]) for n, r in rows.items()}
    leads = {n: round(100 * (rows[n]["fine_tune"] - best[n]), 1) for n in rows}
    assert leads == {30: 20.3, 100: 11.1, 300: -0.3, 1000: -1.6, 3000: 0.3}
    assert "$+20.3$ points at 30 ($70.7 - 50.4$), $+11.1$ at 100 ($84.5 - 73.4$), $-0.3$ at 300, $-1.6$ at 1\\,000" in SOL
    e = {n: {k: 1 - v for k, v in r.items()} for n, r in rows.items()}
    alpha = math.log10(e[30]["scratch_1000"] / e[300]["scratch_1000"])
    beta = math.log10(e[30]["fine_tune"] / e[300]["fine_tune"])
    assert (round(alpha, 2), round(beta, 2)) == (0.68, 0.44)
    a, b = e[30]["scratch_1000"] * 30**alpha, e[30]["fine_tune"] * 30**beta
    assert round((a / b) ** (1 / (alpha - beta))) == 267 and "= 267$" in SOL
    assert "$\\alpha = \\log_{10}(0.500/0.104) = 0.68$ and $\\beta = \\log_{10}(0.293/0.107) = 0.44$" in SOL
    assert rows[30]["probe"] > best[30] and rows[100]["probe"] > best[100] and rows[300]["probe"] < best[300]
    assert all(rows[n]["fine_tune"] > rows[n]["scratch_300"] for n in rows)
    gains = [100 * (rows[n]["scratch_1000"] - rows[n]["scratch_300"]) for n in (300, 1000, 3000)]
    assert round(min(gains)) == 3 and round(max(gains)) == 20 and "wins by 3 to 20 points" in SOL


def test_problem_part_iii():
    rows = curve()

    def labels_needed(score, lo, hi):  # scratch with 1,000 steps, linear in log n
        f = (score - rows[lo]["scratch_1000"]) / (rows[hi]["scratch_1000"] - rows[lo]["scratch_1000"])
        return lo * (hi / lo) ** f

    assert round(labels_needed(rows[30]["fine_tune"], 30, 100)) == 91 and "about 61 labels" in SOL
    assert round(labels_needed(rows[100]["fine_tune"], 100, 300)) == 217 and "about 117 labels" in SOL
    assert rows[300]["scratch_1000"] > rows[300]["fine_tune"]
    source, fine, scratch = 2 * 30_000, 300 * 32, 1000 * 32
    assert source + fine == 69_600 and source / 12 + fine == 14_600 and scratch - fine == 22_400
    assert round(source / (scratch - fine), 1) == 2.7 and "$K = 2.7$" in SOL
    assert round(1000 * 32 / 3000, 1) == 10.7 and round(1000 * 32 / 300) == 107


@pytest.mark.reference
def test_exercise_4_last_block():
    text = run("last_block.py")
    assert "the last stage       open (58053 parameters train): 0.873" in text
    assert "the last two stages  open (72581 parameters train): 0.900" in text
    assert "everything           open (77429 parameters train): 0.916" in text
    assert 77_429 - 72_581 == 4_848 and round(100 * 4_848 / 77_429) == 6
    assert "87.3\\,\\%" in SOL and "90.0\\,\\%" in SOL and "4\\,848 parameters" in SOL and "worth 1.6 points" in SOL


@pytest.mark.reference
def test_exercise_5_adabn():
    text = run("adabn.py")
    for label, score in (("the source, kept  ", "0.835"), ("the 1,000 labelled", "0.785"), ("all 30,000        ", "0.791")):
        assert f"batch-norm statistics from {label}: head trained frozen, {score}" in text
    assert "kept, 83.5\\,\\%; re-estimated on the 1\\,000 labelled images, 78.5\\,\\%; on all 30\\,000" in SOL


@pytest.mark.reference
def test_exercise_6_reinit():
    text = run("reinit.py")
    scores = {"all three stages": 0.916, "stem and two stages": 0.914, "stem and one stage": 0.866, "nothing": 0.646}
    for label, score in scores.items():
        assert f"transferred: {label:20s} -> {score:.3f}" in text
    assert round(100 * (0.914 - 0.866), 1) == 4.8 and round(100 * (0.866 - 0.646)) == 22
    assert "worth 4.8 points and the stem and first stage 22 points" in SOL


@pytest.mark.reference
def test_exercise_7_reverse():
    text = run("reverse.py")
    assert "classes 5-9 -> 0-4, fine-tuned on 1000 labels: 0.809" in text
    assert "classes 0-4 from scratch, same budget:          0.573" in text
    assert round(100 * (0.809 - 0.573), 1) == 23.6 and round(100 * (0.916 - 0.718), 1) == 19.8
    assert round(100 * (0.718 - 0.573), 1) == 14.5 and "same gap of 14.5 points" in SOL


@pytest.mark.reference
def test_exercise_8_digits_canvas():
    text = run("digits_canvas.py")
    assert "scratch                : 30 labels of 7, 8, 9 -> 0.451 (seeds: 0.46 0.50 0.38 0.46 0.47)" in text
    assert "source, true labels    : 30 labels of 7, 8, 9 -> 0.848" in text
    assert "source, shuffled labels: 30 labels of 7, 8, 9 -> 0.408 (seeds: 0.34 0.43 0.47 0.39 0.41)" in text
    scratch, shuffled = [0.46, 0.50, 0.38, 0.46, 0.47], [0.34, 0.43, 0.47, 0.39, 0.41]
    assert sum(b < a for a, b in zip(scratch, shuffled, strict=True)) == 4 and "on four seeds of five" in SOL
    assert round(100 * (0.848 - 0.451)) == 40 and "gives 40 points" in SOL
