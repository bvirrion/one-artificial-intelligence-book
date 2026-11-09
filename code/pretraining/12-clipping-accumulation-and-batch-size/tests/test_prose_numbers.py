"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
import statistics
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/12-clipping-accumulation-and-batch-size.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("differ by at most $1.5 \\times 10^{-8}$ in 110\\,016 entries", "s01_identity", "largest difference 1.49e-08"),
    ("differ by at most $1.5 \\times 10^{-8}$ in 110\\,016 entries", "s01_identity", "110,016 gradient entries"),
    ("With the division, the loss falls to 3.94.", "s03_forget", "4.46,    3.94"),
    ("5.49 at step 10 against 6.06", "s03_forget", "6.28,    6.06,    5.08"),
    ("at step 50 it is still 5.49", "s03_forget", "6.28,    5.49,    5.49,     nan"),
    ("the gradient norm reaches $9.3 \\times 10^{16}$", "s03_forget", "9.28e+16"),
    ("4.485 against 0.572", "s04_adam", "3.6689       0.572"),
    ("4.485 against 0.572", "s04_adam", "3.6719       4.485"),
    ("The default $\\epsilon$ moves it by 0.2\\,\\%", "s05_eps", "AdamW, eps 1e-8           2.19e-03"),
    ("$\\epsilon = 10^{-3}$ by 70\\,\\%", "s05_eps", "AdamW, eps 1e-3           6.95e-01"),
    ("coupled decay by 73\\,\\%", "s05_eps", "Adam, eps 1e-12           7.30e-01"),
    ("a clip at 1.0 by 1.7\\,\\%", "s05_eps", "AdamW, eps 1e-12, clip 1  1.69e-02"),
    ("At $\\epsilon = 10^{-12}$ AdamW's update moves by a millionth", "s05_eps", "AdamW, eps 1e-12          1.10e-06"),
    ("$\\epsilon = 0$ is \\texttt{nan}", "s05_eps", "AdamW, eps 0              nan"),
    ("it ends at 4.708 against 3.647 for the correct loop, and close to the 4.584", "s06_zero_inside",
     "zero_grad inside          4.7080       0.085"),
    ("it ends at 4.708 against 3.647 for the correct loop, and close to the 4.584", "s06_zero_inside",
     "one batch of 2            4.5835       0.695"),
    ("where a gradient over 16 windows has 0.494 and one over two has 0.695", "s06_zero_inside",
     "zero_grad once            3.6474       0.494"),
    ("at 3.613 to 3.636", "s07_clip", "3.6126     1.00, 1.00, 1.00, 1.00"),
    ("at 3.613 to 3.636", "s07_clip", "3.6359     0.00, 0.02, 0.00, 0.00"),
    ("With no clip the mean is 3.733, and seed~2 ends at 3.948", "s07_clip", "3.7026  3.9479  3.5469   3.7325"),
    ("a threshold of 0.5 clips 1\\,\\% of updates", "s07_clip", "3.6281     0.33, 0.34, 0.01, 0.58"),
    ("The norm grows from about 0.44 to 0.66", "s07_clip", "0.45 0.44 0.41 0.44"),
    ("The norm grows from about 0.44 to 0.66", "s07_clip", "0.66 0.64 0.64"),
    ("the run ends at 3.765 against 3.764 unclipped", "s08_always_on", "sgd            15      0.01     3.7649"),
    ("the run ends at 3.765 against 3.764 unclipped", "s08_always_on", "sgd           0.3       inf     3.7641"),
    ("3.7026 here against 3.6689", "s08_always_on", "adamw       0.008       inf     3.7026"),
    ("its norm averages 3.742", "s09_forget_clip", "3.6546      1.00          3.742       1.000"),
    ("$-0.027$ on average over three seeds", "s09_forget_clip",
     "-0.0266, 95 % interval [-0.1228, +0.0695]: undetectable"),
    ("the paired interval of the held-out loss runs from $-0.089$ to $+0.140$", "s10_where",
     "+0.0258, 95 % interval [-0.0888, +0.1403]: undetectable"),
    ("Both placements end at the same norm, 0.250", "s10_where", "3.6461       0.250"),
    ("The number of updates falls from 4\\,000 to 250", "s11_tokens", "64       250"),
    ("at 64 windows, twice the recipe's peak costs 0.67 and half of it 0.02", "s12_second",
     "64      3.8720   3.8530   4.5255"),
    ("8 at the two lower peaks, 4 at the highest", "s12_second", " 4      3.6344   3.5955   3.6110"),
    ("8 at the two lower peaks, 4 at the highest", "s12_second", " 8      3.5986   3.5371   3.8319"),
    ("held-out losses, 3.6473 and 3.6474", "s13_lab", "1 x 16 windows: held-out 3.6473, mean norm 0.494"),
    ("held-out losses, 3.6473 and 3.6474", "s13_lab", "8 x  2 windows: held-out 3.6474, mean norm 0.494"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), (step, printed)


def test_derived_numbers():
    clipped = {0.25: [3.6717, 3.5904, 3.5758], 0.5: [3.6419, 3.6013, 3.6412], 1.0: [3.6473, 3.6662, 3.5943],
               2.0: [3.5670, 3.6740, 3.6358]}
    pooled = (sum(statistics.variance(v) for v in clipped.values()) / 4) ** 0.5
    assert round(pooled, 3) == 0.043 and round(2 * pooled * (2 / 3) ** 0.5, 3) == 0.071
    means = [statistics.mean(v) for v in clipped.values()]
    assert round(max(means) - min(means), 3) == 0.023 and "the four means span 0.023" in TEX
    seed2 = [v[1] for v in clipped.values()]
    assert round(3.9479 - max(seed2), 2) == 0.27 and round(3.9479 - min(seed2), 2) == 0.36
    assert round(3.7325 - statistics.mean(means), 2) == 0.11 and "the mean is 0.11 behind" in TEX
    assert round(4.7080 - 3.6474, 2) == 1.06 and round(4.485 / 0.572, 1) == 7.8 and round(3.6719 - 3.6689, 3) == 0.003
    assert round(3.7026 - 3.6689, 3) == 0.034 and round(3.7083 - 3.7026, 3) == 0.006 and round(3.7083 - 3.6473, 2) == 0.06
    assert round(4.8967 - 3.7640, 2) == 1.13 and 0.3 * 0.5 / 0.01 == pytest.approx(15)
    two = {4: (3.5955, 3.5712), 8: (3.5371, 3.5518), 16: (3.6473, 3.6662), 32: (3.7331, 3.8785), 64: (3.8530, 3.9005)}
    mean = {b: sum(v) / 2 for b, v in two.items()}
    assert round(two[16][0] - two[8][0], 2) == 0.11 and round(two[16][1] - two[8][1], 2) == 0.11
    assert round(mean[32] - mean[16], 2) == 0.15 and round(mean[64] - mean[16], 2) == 0.22
    assert round(mean[4] - mean[8], 2) == 0.04 and 250 // 20 == 12
    assert round(4.5255 - 3.8530, 2) == 0.67 and round(3.8720 - 3.8530, 2) == 0.02
    assert "0.11 nats on both seeds" in TEX and "and doubling it to 32 loses 0.15" in TEX
