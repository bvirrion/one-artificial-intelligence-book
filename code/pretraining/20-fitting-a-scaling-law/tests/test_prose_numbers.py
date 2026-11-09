"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/20-fitting-a-scaling-law.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
SOL = " ".join((ROOT / "parts/pretraining/solutions/20-fitting-a-scaling-law.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Seventeen runs of seven sizes, from 0.7 to 384 tokens a parameter, $4.57 \\times 10^{13}$ operations in all",
     "s01_design", "17 runs, 7 sizes, 4.57e+13 FLOPs"),
    ("from 0.7 to 384 tokens a parameter", "s01_design", "384.4"),
    ("from 0.7 to 384 tokens a parameter", "s01_design", "0.7  3.81e+12    3.6273"),
    ("costs $2.34 \\times 10^{13}$, and the most tokens G5 has seen is 1\\,048\\,576", "s01_design",
     "2.34e+13 FLOPs; the most tokens G5 has seen: 1,048,576"),
    ("The spread runs from 0.0014 for G3 on 4\\,194\\,304 tokens to 0.0478 for G1 on 1\\,048\\,576", "s02_space",
     "2.9109, 2.9136, 2.9122  0.0014"),
    ("The spread runs from 0.0014 for G3 on 4\\,194\\,304 tokens to 0.0478 for G1 on 1\\,048\\,576", "s02_space",
     "3.6880, 3.5957, 3.6197  0.0478"),
    ("the law predicts 2.872 and 2.852 at the target", "s02_space", "rmse 0.0661, worst 0.1334; target 2.872"),
    ("the law predicts 2.872 and 2.852 at the target", "s02_space", "rmse 0.0668, worst 0.1324; target 2.852"),
    ("their errors, 0.066 and 0.067", "s02_space", "on log L  E 2.412"),
    ("both objectives stop after 6 and 21 iterations, report success", "s03_huber",
     "mean, 1 start    6 iterations, objective 6.0e-05, success True"),
    ("both objectives stop after 6 and 21 iterations, report success", "s03_huber",
     "sum, 1 start    21 iterations, objective 1.0e-03, success True"),
    ("predicting 3.35 and 3.31 at the target", "s03_huber", "rmse 0.2639; target 3.354"),
    ("predicting 3.35 and 3.31 at the target", "s03_huber", "rmse 0.2601; target 3.314"),
    ("From 243 starts they reach errors of 0.115 and 0.082", "s03_huber", "rmse 0.1152; target 2.808"),
    ("From 243 starts they reach errors of 0.115 and 0.082", "s03_huber", "rmse 0.0816; target 2.813"),
    ("stops after six iterations at $E = 3.354$", "s03_huber", "E 3.354, a 1.004, b 1.111"),
    ("the fit stops after 21 iterations at $E = 3.308$", "s03_huber", "E 3.308, a 0.800"),
    ("the error over the runs is 0.264", "s03_huber", "rmse 0.2639"),
    ("The floor runs from 1.28 to 2.72 nats, $b$ from 0.21 to 1.15", "s04_bootstrap",
     "E          2.422     1.282     2.464     2.724"),
    ("The floor runs from 1.28 to 2.72 nats, $b$ from 0.21 to 1.15", "s04_bootstrap",
     "b         0.4919    0.2074    0.5178     1.153"),
    ("the target from 2.764 to 2.965 around the fit's 2.872", "s04_bootstrap",
     "2.872, 90 % interval 2.764 to 2.965"),
    ("Over residuals, the floor's interval is 2.05 to 2.63, $b$'s 0.32 to 0.68 and the target's 2.791 to 2.945",
     "s05_seeds", "90 %, residuals   2.050-2.632   0.320-0.677   2.791-2.945"),
    ("The fits with seeds 2 and 3 predict 2.890 and 2.883", "s05_seeds", "2.508         0.533         2.890"),
    ("The fits with seeds 2 and 3 predict 2.890 and 2.883", "s05_seeds", "2.499         0.535         2.883"),
    ("without G4 on 372\\,736 tokens, the law has $b = 1.008$", "s07_loo",
     "372,736  3.7985 +0.0844   +0.6765  2.629  1.008   2.820"),
    ("the error stays between 0.066 and 0.096 and $b$ rises from 0.10 to 0.67", "s06_identify",
     "0.0  0.0955   1.257   0.101   2.895"),
    ("the error stays between 0.066 and 0.096 and $b$ rises from 0.10 to 0.67", "s06_identify",
     "2.7  0.0762   1.271   0.672   2.943"),
    ("the target stays between 2.852 and 2.943", "s06_identify", "2.0  0.0738   1.111   0.313   2.852"),
    ("$E$ and $b$ are correlated at $+0.63$", "s06_identify", "corr(E, b) +0.63"),
    ("with a correlation of $-0.12$, though its own interval, 0.70 to 1.68", "s06_identify", "corr(E, a) -0.12"),
    ("with a correlation of $-0.12$, though its own interval, 0.70 to 1.68", "s04_bootstrap",
     "a          1.109    0.6966     1.063     1.675"),
    ("G4 on 372\\,736 tokens is predicted 0.68 too high, against 0.08 in the full fit", "s07_loo", "+0.0844   +0.6765"),
    ("The leave-one-run-out error is 0.189 against the fit's 0.066", "s07_loo",
     "in-sample rmse 0.0661; leave-one-run-out rmse 0.1894"),
    ("G1 on 18.6 million tokens, the most tokens a parameter, is predicted 0.20 too low", "s07_loo",
     "18,636,800  3.2336 -0.1015   -0.2039"),
    ("it ranges from 2.820 to 2.918", "s07_loo", "4,194,304  2.8023 +0.0939   +0.1339  2.508  0.500   2.918"),
    ("Kaplan's form has the lowest error both ways, 0.046 and 0.070", "s08_compare",
     "kaplan                          4     0.0460    0.0701   2.741"),
    ("the free floor form beats the fixed one, 0.066 against 0.100; left out, the fixed one wins, 0.123 against 0.189",
     "s08_compare", "floor, fixed a and b            3     0.0997    0.1232   2.791"),
    ("The targets run from 2.741 to 2.872", "s08_compare", "hoffmann                        5     0.0661    0.1894   2.872"),
    ("G5 on 2\\,097\\,152 tokens should narrow the target's spread from 0.062 to 0.033", "s09_next",
     "before: the target's sd over the resamples 0.0622"),
    ("G5 on 2\\,097\\,152 tokens should narrow the target's spread from 0.062 to 0.033", "s09_next",
     "G5 on 2,097,152 tokens, 1.17e+13 FLOPs: sd after, expected 0.0330"),
    ("G4 on the same tokens to 0.037", "s09_next", "G4 on 2,097,152 tokens, 5.36e+12 FLOPs: sd after, expected 0.0366"),
    ("Predicted at 3.047, from 2.941 to 3.120, G5 measures 2.9451", "s09_next",
     "predicted 3.047 (2.941 to 3.120), measured 2.9451"),
    ("The target's interval moves from 2.764--2.965 to 2.756--2.925", "s09_next", "sd 0.0620, 90 % 2.764 to 2.965"),
    ("The target's interval moves from 2.764--2.965 to 2.756--2.925", "s09_next", "sd 0.0526, 90 % 2.756 to 2.925"),
    ("The floor form predicts 2.845, from 2.756 to 2.925; Kaplan's form 2.712, from 2.615 to 2.780", "s10_report",
     "2.845, 90 % over runs 2.756 to 2.925"),
    ("The floor form predicts 2.845, from 2.756 to 2.925; Kaplan's form 2.712, from 2.615 to 2.780", "s10_report",
     "2.712, 90 % over runs 2.615 to 2.780"),
    ("The runs span 0.7 to 384 tokens a parameter", "s10_report", "0.7 to 384 tokens a parameter"),
    ("one run carries three quarters of the error of prediction", "s07_loo", "+0.6765"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX or phrase in SOL, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


LEFT_OUT = (0.1046, 0.1411, -0.0283, -0.0365, -0.2039, 0.0572, -0.1190, 0.0017, 0.0207, -0.0190, 0.0812, 0.6765,
            -0.0443, 0.0357, 0.1339, -0.1746, -0.0292)


def test_derived_numbers():
    assert round(2.34e13 / 4.57e13, 2) == 0.51  # half of everything spent so far
    assert round(0.0478 / 0.0014) == 34 and round(3.6880 / 2.7860, 2) == 1.32 and round(0.0132 / 0.0005) == 26
    assert round((1 / 2.80 - 1 / 3.80) * 2.80, 2) == 0.26  # the slope 1/L changes by about a quarter
    assert round(0.0661 / 0.0084, 1) == 7.9 and round(0.02 / 0.0622, 2) == 0.32
    assert round(0.2639 / 0.0661, 1) == 4.0
    assert round((2.965 - 2.764) / (2.724 - 1.282), 2) == 0.14 and round(2.965 / 2.764 - 1, 2) == 0.07
    assert round((2.632 - 2.050) / (2.724 - 1.282), 2) == 0.40 and round((0.677 - 0.320) / (1.153 - 0.207), 2) == 0.38
    assert round((2.945 - 2.791) / (2.965 - 2.764), 2) == 0.77
    assert round(0.0955 - 0.0661, 4) == 0.0294 and round(934_656 / 34_056, 1) == 27.4
    assert round(18_636_800 / 372_736) == 50
    share = 0.6765**2 / sum(e * e for e in LEFT_OUT)
    assert round(share, 2) == 0.75 and round(math.sqrt(sum(e * e for e in LEFT_OUT if e != 0.6765) / 16), 3) == 0.097
    assert round(2.872 - 2.741, 2) == 0.13 and round(2.845 - 2.712, 2) == 0.13
    assert round(5.36e12 / 1.17e13, 2) == 0.46 and round(3.047 - 2.9451, 2) == 0.10
    assert round(2.965 - 2.925, 2) == 0.04 and round(2.764 - 2.756, 3) == 0.008
    assert round(0.0620 - 0.0526, 3) == 0.009 and round(0.0622 - 0.0330, 3) == 0.029
    assert round(11.2 + 11.0 + 35.4 + 40.1 + 124.4 + 117.3 + 73.7 + 74.7 + 264.6 + 298.2) == 1051  # seconds, seeds
