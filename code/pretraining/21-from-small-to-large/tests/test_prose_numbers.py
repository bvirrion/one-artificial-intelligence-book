"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/21-from-small-to-large.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
SOL = " ".join((ROOT / "parts/pretraining/solutions/21-from-small-to-large.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("G1 trains on 10.8 tokens a parameter in 3.9 seconds, G4 on 9.5 in 266.9", "s01_ladder",
     "G1          48,480    524,288          10.8  1.07e+11   3.7626   3.7532      3.9"),
    ("G1 trains on 10.8 tokens a parameter in 3.9 seconds, G4 on 9.5 in 266.9", "s01_ladder",
     "G4         442,080  4,194,304           9.5  1.07e+13   2.8023   2.7906    266.9"),
    ("The best peak is 0.016 for G1 and 0.008 for G3 and G4", "s02_peaks",
     "G1        3.9456   3.8157   3.7626   3.7547   3.7637    0.008 3.7626   0.016"),
    ("G3 ends at 3.8676 and G4 at 4.2661", "s02_peaks", "3.1140   3.8676"),
    ("G3 ends at 3.8676 and G4 at 4.2661", "s02_peaks", "2.8501   4.2661  0.00533 2.8023   0.008"),
    ("G1's best on G4 costs 0.048", "s02_peaks", "G1's best peak, 0.016, on G4: 2.8501, against 2.8023"),
    ("The tied head costs G1 0.27 and 0.32 and gains G4 0.030", "s03_effects",
     "tied head            +0.269, +0.316    +0.050, +0.314            -0.030"),
    ("The wider feed-forward network costs G1 0.058 and 0.071 and gains G3 and G4 0.035 to 0.051", "s03_effects",
     "feed-forward x8      +0.058, +0.071    -0.045, -0.035            -0.051"),
    ("No warmup costs G3 0.27 to 0.29 and G4 0.047", "s03_effects",
     "no warmup            +0.007, +0.015    +0.289, +0.271            +0.047"),
    ("RMSNorm and twice the heads stay within 0.017 everywhere", "s03_effects",
     "twice the heads      -0.001, +0.004    +0.009, -0.017            -0.001"),
    ("the tied head's two seeds at G3 differ by 0.26", "s05_floor", "the tied head's two seeds differ by 0.2639"),
    ("One seed's effect is noisy by 0.0056 at G1 and 0.0121 at G3", "s05_floor", "G1: one seed's effect is noisy by 0.0056"),
    ("One seed's effect is noisy by 0.0056 at G1 and 0.0121 at G3", "s05_floor", "G3: one seed's effect is noisy by 0.0121"),
    ("The tied head is 74 noises at G1 and $-2.5$ at G4", "s05_floor", "tied head               +74.0       +21.3        -2.5"),
    ("the wider feed-forward network $+16.3$ at G1 and $-4.2$ at G4", "s05_floor",
     "feed-forward x8         +16.3        -4.7        -4.2"),
    ("G1 against G4: $-0.50$, with three signs flipped; G3 against G4: $+0.60$, with one", "s04_rank",
     "G1 against G4: rank correlation -0.50; signs that flip: tied head, feed-forward x8, twice the heads"),
    ("G1 against G4: $-0.50$, with three signs flipped; G3 against G4: $+0.60$, with one", "s04_rank",
     "G3 against G4: rank correlation +0.60; signs that flip: tied head"),
    ("At the same tokens no warmup gains G1 0.077 and costs G3 0.383 and G4 0.437", "s06_confound",
     "same tokens  1,048,576          21.6    1,024    -0.0766"),
    ("At the same tokens no warmup gains G1 0.077 and costs G3 0.383 and G4 0.437", "s06_confound",
     "same tokens  1,048,576           2.4    1,024    +0.4370"),
    ("At the same tokens a parameter it costs 0.007, 0.289 and 0.047", "s06_confound",
     "same tokens/param  4,194,304           9.5    4,096    +0.0468"),
    ("four blocks of width 48 end 0.150 worse than G3 and one block of width 80 0.060 better", "s07_shapes",
     "d48h4N4      48     4      4     166,176  2,097,152 8.00e-03    3.2365"),
    ("four blocks of width 48 end 0.150 worse than G3 and one block of width 80 0.060 better", "s07_shapes",
     "d80h4N1      80     4      1     167,280  2,097,152 6.40e-03    3.0264"),
    ("six blocks of 72 end 0.049 worse and two of 112 0.029 better, in 168 seconds against 267", "s07_shapes",
     "d112h8N2    112     8      2     428,736  4,194,304 4.57e-03    2.7729    168.3"),
    ("G1 costs 3\\,\\% of a G4 round and gets 40\\,\\% of the signs right; G3 costs 39\\,\\% and gets 80\\,\\%",
     "s08_proxy", "rank correlation -0.50, signs agree 40%, cost 0.03 of a G4 round (1604 s)"),
    ("G1 costs 3\\,\\% of a G4 round and gets 40\\,\\% of the signs right; G3 costs 39\\,\\% and gets 80\\,\\%",
     "s08_proxy", "rank correlation +0.60, signs agree 80%, cost 0.39 of a G4 round (1604 s)"),
    ("overall 3.9251 against 3.8868 and 3.8819", "s09_inverse",
     "all        3.8868 (0.0066) 3.9251 (0.0063) 3.8819 (0.0109)"),
    ("halves with each doubling of the width up to 128, 0.008, 0.004, 0.002 and 0.002", "s10_mup",
     "lab    128   3.733   3.644   3.658   3.691   4.138   4.835   5.090   0.002   3.6310    +0.0692"),
    ("halves with each doubling of the width up to 128, 0.008, 0.004, 0.002 and 0.002", "s10_mup",
     "lab     64   3.941   3.795   3.752   3.751   3.774   4.494   4.750   0.004   3.7532    +0.0027"),
    ("The width-32 best costs the wider models 0.003, 0.069 and 0.807 nats", "s10_mup",
     "lab    256   3.407   3.347   3.511   3.964   4.753   5.090   5.156   0.002   3.3357    +0.8069"),
    ("the base's rate costs them 0.004, 0.014 and 0.060", "s10_mup",
     "muP     64   4.194   3.889   3.777   3.742   3.742   3.786   4.473   0.016   3.7388    +0.0041"),
    ("the base's rate costs them 0.004, 0.014 and 0.060", "s10_mup",
     "muP    128   4.160   3.849   3.726   3.677   3.699   3.834   4.519   0.016   3.6549    +0.0143"),
    ("the base's rate costs them 0.004, 0.014 and 0.060", "s10_mup",
     "muP    256   4.135   3.823   3.711   3.649   3.634   3.692   4.577   0.016   3.5832    +0.0599"),
    ("at a master rate of 0.016 the loss falls with each doubling, 3.817, 3.742, 3.699 and 3.634", "s10_mup",
     "muP     32   4.266   3.975   3.856   3.826   3.817   3.833   4.439   0.008   3.8233    +0.0000"),
    ("the lab's at 0.008 falls to 3.691 and rises again to 3.964", "s10_mup", "3.691   4.138"),
    ("The lab's width 256 at its own best rate ends at 3.3357 over three seeds; muP's at its best, 3.5832",
     "s10_mup", "0.002   3.3357"),
    ("muP's width 256 ends at 3.5832, the lab's at 3.3357", "s10_mup", "0.016   3.5832"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX or phrase in SOL, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(442_080 / 48_480, 1) == 9.1 and round(1.07e13 / 1.07e11) == 100 and round(266.9 / 3.9) == 68
    assert round(3.7626 - 3.7547, 3) == 0.008 and round(3.7637 - 3.7547, 3) == 0.009
    assert round(3.8676 - 3.0868, 2) == 0.78 and round(2.8501 - 2.8023, 3) == 0.048
    assert round(0.2639 / 0.0121) == 22 and round(0.0468 / 0.4370, 2) == 0.11
    assert round(21.6 / 2.4) == 9 and round(442_080 / 171_264, 1) == 2.6
    assert round(3.2365 - 3.0868, 3) == 0.150 and round(3.0868 - 3.0264, 3) == 0.060
    assert round(2.8515 - 2.8023, 3) == 0.049 and round(2.8023 - 2.7729, 3) == 0.029
    assert round(3.6880 - 3.5738, 2) == 0.11 and round(3.9235 - 3.8867, 3) == 0.037
    assert round(16_896 / 48_480, 2) == 0.35 and round(33_792 / 171_264, 2) == 0.20
    assert round(50_688 / 442_080, 3) == 0.115
    assert round(8e-3 / 1.56e-2, 2) == 0.51 and round(8e-3 / 7.66e-3, 2) == 1.04 and round(5.333e-3 / 5.89e-3, 1) == 0.9
    assert round(3.5832 - 3.3357, 2) == 0.25 and round(3.6549 - 3.5832, 2) == 0.07 and round(3.6310 - 3.3357, 2) == 0.30
    assert 8e-3 * 64 / 256 == 2e-3  # the recipe's rule at width 256
