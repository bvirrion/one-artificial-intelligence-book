"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "08-stabilising-gans"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("give, on the same pair of rings, estimates of 0.000, 0.459 and 0.093 for a distance of 0.630",
     "s05_gp", "penalty        : E_p f - E_q f    0.459"),
    ("16 at $\\theta = 1$ and 380 at $\\theta = 0.03$", "s01_lines", "0.03       0.03      0.6931          0.6898           1.249213        379.8754"),
    ("The minimax gradient is $0.0006$ far away", "s01_lines", " 1.00       1.00      0.6931          0.6931           0.000570         16.1762"),
    ("giving 0.7996 against $\\sqrt{2/\\pi} = 0.7979$", "s02_w1_1d", "scale, q = N(0, 4): sorted 0.7996, exact 0.7979, best f 0.7996"),
    ("$\\tanh$ finds 0.866 of the shift", "s02_w1_1d", "tanh 0.8660"),
    ("gives $W_1 \\approx 0.630$", "s03_critic", "(1,000-point matching): 0.630"),
    ("the gap is $8.5 \\times 10^{-5}$ with a gradient below 0.001", "s04_clip_range", "0.010       8.504e-05      0.0009555"),
    ("at $c = 1$ the gap is 73 and the gradient 428", "s04_clip_range", "1.000           73.39          428.3"),
    ("with probability 0.547 to 0.558", "s04_clip_range", "0.100          0.1045          0.847       0.123            0.547"),
    ("bounds $W_1$ by 0.09 to 0.17 against 0.630", "s04_clip_range", "428.3       0.171            0.558"),
    ("1.021 on average and at most 1.335", "s05_gp", "|grad f| on the lines mean   1.021, max    1.335; P(f(x) > f(y)) 0.677"),
    ("with a gap of 484", "s05_gp", "no create_graph: E_p f - E_q f  484.470"),
    ("1.008, 1.016 and 1.000 by an exact singular value decomposition", "s06_sn", "1.008 1.016 1.000"),
    ("averages 0.234 on the lines and never exceeds 0.401", "s06_sn", "E_p f - E_q f 0.093; |grad f| on the lines mean 0.234, max 0.401"),
    ("With $\\gamma = 0.1$ it covers 2, 6, then all 8 clusters", "s07_r1", "R1 weight 0.1: modes every 1,000 steps 2 6 8 8; on a cluster 0.52"),
    ("52 and 35\\,\\% of the samples lie on a cluster, against 93\\,\\%", "s07_r1", "R1 weight 1.0: modes every 1,000 steps 0 0 5 8; on a cluster 0.35"),
    ("swings between 0.88 and 2.38", "s08_ttur", "2.12/0.22 1.04/0.11 0.88/0.10 2.38/0.21"),
    ("keeps its mean between 1.37 and 1.72 and its spread between 0.32 and 0.76", "s08_ttur",
     "1.47/0.59 1.72/0.32 1.53/0.42 1.37/0.76"),
    ("lets the mean wander from 1.22 to 2.02", "s08_ttur", "2.02/0.42 1.53/0.44 1.69/0.49 1.28/0.60 1.79/0.49 1.23/0.58 1.57/0.45 1.22/0.42"),
    ("a sliced distance to the ring of 1.59 to 1.72", "s09_compare_ring", "non-saturating     1  3 2 2 2                         0.93      1.716"),
    ("R1 reaches 8, 8 and 7", "s09_compare_ring", "R1, 0.1            2  1 6 7 7"),
    ("WGAN with clipping, still climbing at the end, 7, 5 and 4", "s09_compare_ring", "WGAN, clipping     2  0 0 3 4"),
    ("spectral normalisation is the slowest here, 9.4 to 11.2\\,ms", "s09_compare_ring", "0.138          9.4"),
    ("Without a penalty the style generator ends at 1\\,050", "s10_style", "reader sure 0.284, classes found 6, Frechet 1050.09"),
    ("brings it to 633 and raises the reader's confidence to 53\\,\\%", "s10_style", "reader sure 0.532, classes found 7, Frechet 632.59"),
    ("It has 40\\,529 parameters", "s10_style", "generator 40529 parameters, 16640 of them in the mapping network"),
    ("The class entropy falls from 2.47 bits to 0, the feature spread from 0.861 to 0", "s11_truncation",
     "1.00        0.532                      7      2.47 bits           0.861   632.59"),
    ("from 633 to 1\\,219", "s11_truncation", "0.00        0.000                      1     -0.00 bits           0.000  1219.10"),
    ("14.5\\,\\% of the mixes take A's class, 24.7\\,\\% take B's", "s12_mixing", "A, B, B                          0.145       0.247"),
    ("40.6\\,\\% take A's class and 77\\,\\% are closer to A", "s12_mixing", "A, A, B                          0.406       0.071                 0.770"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_derived():
    assert round(100 * 0.459 / 0.630) == 73
    assert round(100 * (1 - 0.145 - 0.247)) == 61
    assert round(1.0 / 0.03) == 33
    assert round(100 * 16640 / 40529) == 41
    assert round(632.59 / 164.5) == 4
