"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/10-initialisation-and-weight-decay-for-language-models.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("$\\ln 528 = 6.2691$", "s01_first_loss", "ln 528 = 6.2691"),
    ("The excess is between $-0.004$ and $0.020$", "s01_first_loss", "     1     119,488      6.2652  -0.0039"),
    ("The excess is between $-0.004$ and $0.020$", "s01_first_loss", "     8     467,584      6.2888   0.0197"),
    ("0.028 after the embeddings; 0.039, 0.049, 0.064, 0.089, 0.130 and 0.163 after blocks 1, 2, 4, 8, 16 and 24",
     "s02_variance", "after the embeddings 0.028, then after blocks 1, 2, 4, 8, 16, 24: 0.039, 0.049, 0.064, 0.089,"
     " 0.130, 0.163"),
    ("What the head reads has a standard deviation of 1.000", "s02_variance", "what the head reads: std 1.000"),
    ("each branch adds 0.00047 on average", "s03_theory", "d = 64: each branch adds a variance of 0.00047"),
    ("the sum of the parts is 0.02354 against a measured 0.02642", "s03_theory",
     "after 24 blocks: measured variance 0.02642, sum of the parts 0.02354"),
    ("At $d = 128$, 0.00220 per branch, and 0.10630 against 0.10527", "s03_theory",
     "after 24 blocks: measured variance 0.10527, sum of the parts 0.10630"),
    ("a standard deviation of 0.034 or 0.035 at every depth, against 0.040 to 0.163", "s04_scale",
     "    24      6.2849   6.2898   0.163, 0.035"),
    ("The first loss is 24.27", "s05_head", "head drawn with std 1.0: first loss 24.27"),
    ("falls from 24.31 to 6.84 by step 50, while the default is at 5.22", "s05_head",
     "head std 1.0             training loss at steps 1, 10, 50, 100, 300: 24.31, 14.77, 6.84, 5.00, 4.33"),
    ("the held-out loss is 4.489 against 4.460", "s05_head", "6.30, 5.99, 5.22, 4.72, 4.41 ; held-out 4.460"),
    ("the held-out loss is 4.489 against 4.460", "s05_head", "4.33 ; held-out 4.489"),
    ("at step 50 by 0.135, 0.175 and 0.226", "s06_short", "1     5.215   5.080   4.460 4.393"),
    ("by 0.067, 0.049 and 0.160", "s06_short", "2     5.024   4.849   4.396 4.347"),
    ("by 0.067, 0.049 and 0.160", "s06_short", "3     5.196   4.970   4.458 4.298"),
    ("2.2 tokens per parameter", "s07_long", "2.2 tokens per parameter"),
    ("3.427 against 3.445", "s07_long", "default: 4.004, 3.675, 3.501, 3.454; at the end 3.445"),
    ("3.427 against 3.445", "s07_long", "scaled : 3.952, 3.630, 3.472, 3.431; at the end 3.427"),
    ("The norm gains fall from 1.000 to 0.929", "s08_decay_all", "norm gains, mean             1.000         0.929"),
    ("to 0.056, 0.440 and 0.586. Held-out loss 3.298", "s08_decay_all", "linear rows, mean norm       0.172         0.586"),
    ("Book~5's rule decays 99.3\\,\\%", "s09_groups", "15 tensors, 169,984 parameters (99.3%)"),
    ("the rule by type, 77.1\\,\\%", "s09_groups", "13 tensors, 132,096 parameters (77.1%)"),
    ("Held-out loss 3.298 with everything decayed, 3.271 with Book~5's rule, 3.272 by type, 3.263 with no decay",
     "s10_compare", "the lab's, matrices     3.271       1.084"),
    ("3.272 by type, 3.263 with no decay", "s10_compare", "none                    3.263       1.067"),
    ("At 0.01 the rules tie, 3.266 and 3.264. At 1, decaying everything gives 3.679; by type, 3.392", "s11_strength",
     "everything              3.266    3.679"),
    ("by type, 3.392", "s11_strength", "by type                 3.264    3.392"),
    ("\\texttt{ValueError: some parameters appear in more than one parameter group}", "s12_tied",
     "ValueError: some parameters appear in more than one parameter group"),
    ("77.1\\,\\%, 71.5\\,\\% and 72.0\\,\\% of the parameters decay", "s13_lab", "98,304 of 137,472 decay (71.5%)"),
    ("The stream after 24 scaled blocks has a standard deviation of 0.035", "s13_lab",
     "the stream's std after the last block 0.035"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    assert round(0.02 * math.sqrt(64), 2) == 0.16 and round(0.16**2 / 2, 3) == 0.013
    assert round(0.163 / 0.039) == 4 and abs(0.02642 / 0.02354 - 1) < 0.13 and abs(0.10527 / 0.10630 - 1) < 0.11
    assert [round(a - b, 3) for a, b in ((5.215, 5.080), (5.024, 4.849), (5.196, 4.970))] == [0.135, 0.175, 0.226]
    assert [round(a - b, 3) for a, b in ((4.460, 4.393), (4.396, 4.347), (4.458, 4.298))] == [0.067, 0.049, 0.160]
    assert [round(a - b, 3) for a, b in ((4.004, 3.952), (3.675, 3.630), (3.501, 3.472), (3.454, 3.431))] == [
        0.052, 0.045, 0.029, 0.023]
    assert round(3.445 - 3.427, 3) == 0.018 and round(0.018 / 0.006) == 3 and "0.018 on one seed" in TEX
    assert round(4.489 - 4.460, 3) == 0.029 and "0.029 of held-out loss" in TEX
    assert round(3.298 - 3.271, 3) == 0.027 and "costs 0.027" in TEX
    assert round(3.679 - 3.392, 2) == 0.29 and round(3.392 - 3.263, 2) == 0.13
    v0, v = 0.028**2, 0.00047
    ratio = [math.sqrt(v0 + 2 * n * v) / math.sqrt(v0 + v) for n in (8, 48)]
    assert round(ratio[0], 1) == 2.6 and round(ratio[1]) == 6 and "makes it six times" in TEX
    assert round((33792 + 4096) / 171264, 3) == 0.221 and "22.1\\,\\%" in TEX
    assert round(math.exp(-2 * 0.1), 2) == 0.82 and "0.82 at $\\lambda = 0.1$" in TEX
