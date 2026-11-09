"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "20-the-encoder-decoder-transformer"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_counts():
    text = run("counts.py")
    for d, ff, enc, dec in ((32, 128, 12_704, 16_992), (512, 2048, 3_152_384, 4_204_032)):
        assert 4 * d * d + 2 * d * ff + ff + 9 * d == enc and 8 * d * d + 2 * d * ff + ff + 15 * d == dec
        assert f"encoder layer {enc} (module {enc}), decoder layer {dec} (module {dec})" in text
    assert "nn.Transformer at the paper's size: 44140544; with a shared table of 37,000 words: 63084544" in text
    assert 6 * 3_152_384 + 6 * 4_204_032 + 2 * 1024 == 44_140_544 and 37_000 * 512 == 18_944_000
    assert "44\\,140\\,544" in SOL and "63\\,084\\,544" in SOL and "12\\,704 and 16\\,992" in SOL
    assert round((65e6 - 44_140_544) / 512) // 1000 == 40  # the vocabulary that would give 65 million


def test_exercise_2_floor():
    text = run("floor.py")
    assert "the floor: 0.6646" in text and "cross-entropy of the best logits: 0.6646" in text
    assert "their probability for the label: 0.9028; gap 5.784" in text
    assert "= 0.6646$" in SOL and "by $\\ln(0.9028/0.00278) = 5.784$" in SOL and "0.002 above the floor" in SOL
    assert round(0.667 - 0.6646, 3) == 0.002


def test_exercise_3_rates():
    text = run("rates.py")
    assert "d  32, warmup  400: peak 0.00884 after 400 steps" in text
    assert "d  64, warmup  400: peak 0.00625 after 400 steps" in text
    assert "d 512, warmup 4000: peak 0.00070 after 4000 steps" in text
    assert round(0.00884 / 0.000699, 1) == 12.6 and math.isclose(4 * math.sqrt(10), 12.65, rel_tol=1e-3)
    assert "Our peak is 12.6 times the paper's" in SOL


@pytest.mark.reference
def test_exercise_4_no_mask():
    text = run("no_mask.py")
    assert "without it   : tokens, teacher-forced 0.998; free: tokens 0.085, sentences 0.000" in text
    assert "with the mask: tokens, teacher-forced 1.000; free: tokens 1.000, sentences 1.000" in text
    assert "Teacher-forced, 99.8\\,\\% of the words are right; running free, 8.5\\,\\% of the words and no sentence" in SOL
    assert "it scores 99.8\\,\\% of the words with teacher forcing and writes no sentence right" in TEX


@pytest.mark.reference
def test_exercise_5_and_8_positions():
    text = run("positions.py")
    for removed, tokens, sentences in (("nothing", "1.000", "1.000"), ("source", "0.818", "0.268"),
                                       ("target", "0.948", "0.554"), ("source and target", "0.810", "0.257")):
        assert f"positions removed from {removed:17s}: tokens, teacher-forced {tokens}, sentences {sentences}" in text
    assert "the decoder's first scores for the two sentences differ by 9.5e-07" in text
    assert "81.8\\,\\% of the words and 26.8\\,\\% of the sentences; from the target, 94.8 and 55.4\\,\\%" in SOL
    assert "from both, 81.0 and 25.7\\,\\%" in SOL and "$9.5\\times10^{-7}$" in SOL


@pytest.mark.reference
def test_exercise_6_bigger():
    text = run("bigger.py")
    assert "d 64, N 4, as in the sweep : tokens 0.984, sentences 0.849" in text
    assert "d 64, N 4, the rate of d 32: tokens 0.866, sentences 0.401" in text
    assert "d 64, N 4, twice the steps : tokens 0.999, sentences 0.990" in text
    assert "40.1\\,\\% of the sentences against 84.9\\,\\%" in SOL and "it reaches 99.0\\,\\%" in SOL


@pytest.mark.reference
def test_exercise_7_equal():
    text = run("equal.py")
    for steps, share in ((150, "0.141"), (250, "0.634"), (300, "0.838")):
        assert (f"after {steps} steps: every forced top score right {share}, right running free {share},"
                f" sentences where they differ 0") in text
    assert "14.1, 63.4 and 83.8\\,\\%, with no sentence where they differ" in SOL


@pytest.mark.reference
def test_weekend_problem_gap():
    text = run("gap.py")
    assert ("after 250 steps: p 0.915; sentences right 0.634; mean of p^T 0.433; p^(mean T) 0.413;"
            " mean T 9.90") in text
    assert "after 300 steps: p 0.978; sentences right 0.838; mean of p^T 0.801; p^(mean T) 0.799" in text
    assert "T  4- 8: 559 sentences, right 0.996, p^T 0.532" in text
    assert "T 13-19: 334 sentences, right 0.060, p^T 0.277" in text
    assert "T  9-12: 107 sentences, right 0.757, p^T 0.790" in text
    assert "wrong words per wrong sentence: 2.31; if errors were independent 1.68" in text
    assert "wrong words per wrong sentence: 1.37; if errors were independent 1.15" in text
    assert "right words after the first error: 0.334" in text and "right words after the first error: 0.388" in text
    assert "0.98 0.95 0.90 0.89 0.90 0.92 0.94 0.95 0.90 0.86 0.85 0.84 0.88 0.89 0.94 0.98" in text
    assert round(1 - 9.90 * (1 - 0.915), 2) == 0.16 and round(1 - 9.90 * (1 - 0.978), 2) == 0.78
    assert round(0.99**10, 3) == 0.904 and round(0.99**22, 3) == 0.802 and round(math.log(0.8) / math.log(0.99), 1) == 22.2
    assert round(0.95 ** (1 / 20), 4) == 0.9974
    assert "this is 0.16 after 250 steps and 0.78 after 300" in SOL and "$97.8 - 83.8 = 14.0$ points" in SOL
