"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/18-scaling-laws.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("it promises a loss of 0.82 nats a token", "s05_extrapolate", "10^12 0.821; under 0.827"),
    ("with $R^2$ above 0.98", "s03_loglog", "R^2 0.9799"),
    ("models of 48\\,480 to 934\\,656 parameters", "s02_tokens", "G1        48,480"),
    ("is 256 updates, with a warmup of 100 and a peak of $8 \\times 10^{-3}$", "s01_point",
     "262,144 tokens, 256 updates; peak 0.008, warmup 100"),
    ("Of its 171\\,264 parameters, 99\\,584 are outside", "s01_point", "parameters 171,264 (99,584 outside"),
    ("Its held-out loss is 3.8700.", "s01_point", "held-out loss 3.8700"),
    ("end within 0.017 of each other, near 3.87", "s02_tokens", "G1        48,480      3.8867"),
    ("end within 0.017 of each other, near 3.87", "s02_tokens", "G3       171,264      3.8700"),
    ("G4 leads G1 by 0.33; at 4\\,194\\,304 tokens by 0.58, at 2.802 against 3.380", "s02_tokens",
     "G4       442,080      3.8720      3.3555      2.8023"),
    ("G1's exponent in tokens is 0.050, G3's 0.103 and G4's 0.117", "s03_loglog", "G1: L = 7.33 D^-0.0504"),
    ("G1's exponent in tokens is 0.050, G3's 0.103 and G4's 0.117", "s03_loglog", "G3: L = 14.02 D^-0.1027"),
    ("G1's exponent in tokens is 0.050, G3's 0.103 and G4's 0.117", "s03_loglog", "G4: L = 16.69 D^-0.1166"),
    ("G3's and G4's, 99.5\\,\\%", "s03_loglog", "R^2 0.9951"),
    ("the three seeds end at 3.404, 3.781 and 3.736, a standard deviation of 0.206", "s08_noise",
     "3.4041, 3.7808, 3.7364; mean 3.6404, sd 0.2059"),
    ("With 100 updates: 3.415, 3.454 and 3.410, a standard deviation of 0.024", "s08_noise",
     "3.4149, 3.4535, 3.4098; mean 3.4261, sd 0.0239"),
    ("Neighbouring sizes of the grid are 0.002 to 0.469 apart", "s08_noise", "0.017, 0.002, 0.273, 0.059, 0.469, 0.109"),
    ("is 0.002 at 262\\,144 tokens, where the line explains 24\\,\\% of the variance", "s04_params",
     "+0.0024   0.238"),
    ("0.037 at 1\\,048\\,576 tokens, where G5 is 0.37 below G1", "s04_params",
     " 1,048,576   3.688   3.574   3.415   3.355   3.315         +0.0368"),
    ("and 0.087 at 4\\,194\\,304 tokens", "s04_params", "+0.0866   0.939"),
    ("the five sizes are flat within 0.054", "s04_params", "   262,144   3.887   3.924   3.870   3.872   3.874"),
    ("0.116 for the straight line, 0.067 for Kaplan's form and 0.097 for the floor form", "s06_form",
     "line      rmse 0.1163"),
    ("0.116 for the straight line, 0.067 for Kaplan's form and 0.097 for the floor form", "s06_form",
     "kaplan    rmse 0.0673"),
    ("0.116 for the straight line, 0.067 for Kaplan's form and 0.097 for the floor form", "s06_form",
     "hoffmann  rmse 0.0969: E 1.959e-12"),
    ("Past the shortest length: 0.090, 0.032 and 0.055, with a floor of 1.492", "s06_form", "line      rmse 0.0897"),
    ("Past the shortest length: 0.090, 0.032 and 0.055, with a floor of 1.492", "s06_form", "kaplan    rmse 0.0322"),
    ("Past the shortest length: 0.090, 0.032 and 0.055, with a floor of 1.492", "s06_form",
     "hoffmann  rmse 0.0546: E 1.492 (nats), a 0.8415"),
    ("run from 0.551 to 1.564", "s06_form", "100 times G5 on 10^12 tokens: 0.551"),
    ("run from 0.551 to 1.564", "s06_form", "100 times G5 on 10^12 tokens: 1.564"),
    ("Its exponent in $P$ is 0.84 or 0.93", "s06_form", "a 0.9327"),
    ("(0.84 against 0.16 on our eight runs)", "s06_form", "aP 0.1578"),
    ("with $B = -160$ and $b = 2.58$, at a root mean square error of 0.350", "s07_unbounded",
     "E 3.402, A 1.116e+04, a 0.9849, B -160.1, b 2.577; rmse 0.3498"),
    ("with a floor of $-1\\,438$ nats and an error of 0.096", "s07_unbounded",
     "E -1438, A 5573, a 0.8867, B 1445, b 0.0002264; rmse 0.0961"),
    ("reports that its tolerance is satisfied", "s07_unbounded", "`ftol` termination condition is satisfied."),
    ("it runs out of evaluations", "s07_unbounded", "The maximum number of function evaluations is exceeded."),
    ("Both runs warn \\texttt{invalid value encountered in log}", "s07_unbounded",
     "1 warnings: ['invalid value encountered in log']"),
    ("held up by a term in $D$ of $1\\,445 \\times D^{-0.0002}$", "s07_unbounded", "B 1445, b 0.0002264"),
    ("falls from 0.087 to 0.059 at 4\\,194\\,304 tokens", "s09_scale",
     " 4,194,304                  0.0866                          0.0588"),
    ("sets our 0.059 in $N$ and 0.117 in $D$", "s09_scale", "this grid, G4 in D; G1-G5 in N      0.059  0.117"),
    ("Kaplan et al.'s 0.076 and 0.095, Hoffmann et al.'s 0.34 and 0.28, and Hestness et al.'s 0.066", "s09_scale",
     "Hoffmann et al. 2022, eq. 10        0.340  0.280"),
    ("G1's 48\\,480 parameters hold only 12\\,640 outside", "s09_scale", "12,640 to 791,296 non-embedding"),
    ("A token is 1.987 characters, so 0.6 bits a character is 0.827 nats a token", "s05_extrapolate",
     "1.987 characters a token; 0.6 bits a character is 0.827 nats a token"),
    ("G3's line reaches 1.669 at $10^{9}$ tokens and 0.821 at $10^{12}$, below that floor from $9.3 \\times 10^{11}$",
     "s05_extrapolate", "G3: 10^9 tokens 1.669, 10^12 0.821; under 0.827 past 9.3e+11 tokens"),
    ("G4's crosses it at $1.6 \\times 10^{11}$; G1's not before $6.5 \\times 10^{18}$", "s05_extrapolate",
     "G4: 10^9 tokens 1.489, 10^12 0.665; under 0.827 past 1.6e+11 tokens"),
    ("G4's crosses it at $1.6 \\times 10^{11}$; G1's not before $6.5 \\times 10^{18}$", "s05_extrapolate",
     "under 0.827 past 6.5e+18 tokens"),
    ("G4's line fits its three points with $R^2 = 0.996$", "s03_loglog", "exponent 0.1166   R^2 0.9957"),
    ("the grid's loss at 4 million tokens is 2.80, the reference floor 0.83", "s10_ladder",
     "grid, 4,194,304 tokens: best G4, 2.802 nats"),
    ("The bigram rung is 2.643 bits a character, the 3-gram 2.108 and the back-off 1.863", "s10_ladder",
     "bigram    3.641 nats a token, 2.643 bits a character"),
    ("The bigram rung is 2.643 bits a character, the 3-gram 2.108 and the back-off 1.863", "s10_ladder",
     "backoff   2.566 nats a token, 1.863 bits a character"),
    ("2.809 at 262\\,144 tokens, 2.436 at 1\\,048\\,576 and 2.034 at 4\\,194\\,304", "s10_ladder",
     "grid, 1,048,576 tokens: best G4, 3.355 nats, 2.436 bits"),
    ("942\\,848 parameters on 11.3 million tokens of 128-token windows, reaches 1.828", "s10_ladder",
     "942,848 parameters, 11,264,000 tokens in windows of 128: 2.518 nats, 1.828 bits"),
    ("Read off one curve, the exponents are 0.058, 0.116 and 0.129 instead of 0.050, 0.103 and 0.117", "s11_one_curve",
     "G3: exponent 0.1027 from three runs, 0.1162 from one run's curve (R^2 0.9758)"),
    ("Read off one curve, the exponents are 0.058, 0.116 and 0.129 instead of 0.050, 0.103 and 0.117", "s11_one_curve",
     "G4: exponent 0.1166 from three runs, 0.1288 from one run's curve (R^2 0.9872)"),
    ("At 262\\,144 tokens, the long runs are 0.08 to 0.10 worse", "s11_one_curve",
     "G3       262,144      3.8700                    3.9741"),
    ("with an $R^2$ of 0.98 to 0.99", "s11_one_curve", "0.0576 from one run's curve (R^2 0.9931)"),
    ("G1 ends 0.013 better and G3 and G4 0.030 and 0.031 worse", "s12_batch",
     "G3 on 4,194,304 tokens: 1024 updates of 64 windows 2.9411, 4096 of 16 2.9109"),
    ("the floor form fits better, at 0.046 against 0.055, with a floor of 1.528 instead of 1.492", "s12_batch",
     "law: rmse 0.0464, E 1.528, b 0.228"),
    ("$4.84 \\times 10^{13}$ operations. At the smallest run's rate they predict 33.7 minutes; they took 20.3",
     "s13_cost", "the grid: 4.84e+13 FLOPs, predicted 33.7 min, measured 20.3 min"),
    ("against $9.52 \\times 10^{11}$ from", "s13_cost", "G3 1,048,576 B16 w100  9.52e+11"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX or phrase in " ".join(
        (ROOT / "parts/pretraining/solutions/18-scaling-laws.tex").read_text(encoding="utf8").split()), phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(3.8867 - 3.8700, 3) == 0.017 and round(3.6880 - 3.3555, 2) == 0.33 and round(3.3801 - 2.8023, 2) == 0.58
    assert round(4_194_304 / 3_710_719, 2) == 1.13 and round(934_656 / 48_480) == 19 and 2**22 // 2**18 == 16
    assert round(3.688 - 3.315, 2) == 0.37 and round(3.924 - 3.870, 3) == 0.054
    assert round(3.7808 - 3.4041, 2) == 0.38 and round(0.2059 / 0.0239, 1) == 8.6
    assert round(0.059 / 0.0239, 1) == 2.5 and round(0.469 / 0.0239) == 20
    assert round(4677 * 48_480**-0.8415, 2) == 0.53 and round(4677 * 934_656**-0.8415, 2) == 0.04
    assert round(1.564 / 0.551, 1) == 2.8 and abs(16.69 * 2e8**-0.1166 - 1.79) < 0.02
    assert round(0.6 * 1.987 * 0.693147, 3) == 0.826 and round(1.3 * 1.987 * 0.693147, 2) == 1.79
    assert round(11_264_000 / 4_194_304, 1) == 2.7 and 4096 - 256 == 3840
    assert round(3.9686 - 3.8867, 2) == 0.08 and round(3.9741 - 3.8700, 2) == 0.10
    assert round(3.7097 - 3.6880, 2) == 0.02 and round(3.5359 - 3.4149, 2) == 0.12
    assert 1.10 < 0.1288 / 0.1166 < 0.1162 / 0.1027 < 0.0576 / 0.0504 < 1.15
    assert round(3.3801 - 3.3667, 3) == 0.013 and round(2.8331 - 2.8023, 3) == 0.031
    assert round(0.0866 / 0.0588, 2) == 1.47 and round(12_640 / 48_480, 2) == 0.26
