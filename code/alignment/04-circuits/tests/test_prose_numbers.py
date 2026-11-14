"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/04-circuits.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/04-circuits"

CLAIMS = [
    ("On the first copy its loss is 2.63 nats per token; on the second, which it has just read, 2.71",
     "s01_no_copy", "first copy 2.63 nats, second copy 2.71"),
    ("predicts the second copy at 0.38 nats", "s05_longer", "4000         3.41          0.38"),
    ("On random tokens BASE is lost: 11.95 nats", "s01_no_copy", "first copy 11.95 nats, second copy 11.96"),
    ("105\\,088 parameters against BASE's 942\\,848", "s02_attn_only", "105,088 parameters"),
    ("105\\,088 parameters against BASE's 942\\,848", "s02_attn_only", "942,848 parameters"),
    ("A third of the batch's predictions, 0.349", "s03_data", "inside a second copy: 0.349"),
    ("3.49 on the first copy and to 3.42 on the second", "s04_train", "1000         3.49          3.42"),
    ("falls from 3.42 to 0.65, while the first copy's rises a little, from 3.49 to 3.55", "s05_longer",
     "2000         3.55          0.65"),
    ("\\texttt{head.1.0} puts 0.34 of its attention", "s06_scores", "head.1.0            0.01         0.06        0.34"),
    ("Both heads of block~0 look at the previous token, 0.23 and 0.22", "s06_scores",
     "head.0.1            0.22         0.25"),
    ("reaches 0.17 on the same score", "s06_scores", "head.1.1            0.17         0.26"),
    ("the second copy costs 3.52 nats", "s07_ablate", "head.1.0                     3.40          3.52"),
    ("without both heads of block~0, 3.66", "s07_ablate", "head.0.0 + head.0.1          3.98          3.66"),
    ("moves the second copy's loss from 0.40 to 0.44", "s07_ablate", "head.1.1                     3.67          0.44"),
    ("each of block~0's heads moves it to 1.31 and 1.15", "s07_ablate", "head.0.0                     3.76          1.31"),
    ("each of block~0's heads moves it to 1.31 and 1.15", "s07_ablate", "head.0.1                     3.72          1.15"),
    ("for 0.674 of the 512 tokens, with an eigenvalue score of 0.812", "s09_ov",
     "head.1.0             0.674              0.812"),
    ("K-composition 0.205 and 0.207, against $0.125 \\pm 0.004$", "s08_qk", "0.125 +- 0.004"),
    ("K-composition 0.205 and 0.207, against $0.125 \\pm 0.004$", "s08_qk", "head.1.0 <- head.0.1                0.207"),
    ("\\texttt{head.1.1}'s keys read it less, 0.131 and 0.150", "s08_qk", "head.1.1 <- head.0.1                0.150"),
    ("at 0.75 nats on text and 0.21 on random tokens", "s10_handmade", "first copy 11.44 nats, second copy 0.75"),
    ("at 0.75 nats on text and 0.21 on random tokens", "s10_handmade", "first copy 11.54 nats, second copy 0.21"),
    ("ends at 2.79 nats on the second copy, against 3.36 on the first", "s11_one_block",
     "second copy     6.28  3.74  3.49  3.30  3.10  2.98  2.88  2.81  2.79"),
    ("\\texttt{head.0.1} at 0.55 and \\texttt{head.0.3} at 0.48", "s12_base_heads", "head.0.3            0.48"),
    ("Ablating the head removes the copy (3.52), and so does keeping only the head (3.68)", "s13_claim_one_head",
     "everything else ablated: second copy 3.68"),
    ("keep the second copy at 0.44 nats: 0.987 of the copying, measured from all heads ablated (4.09) to none (0.40)",
     "s14_claim", "share of the copying the circuit alone keeps: 0.987"),
    ("necessary (3.99 without them)", "s14_claim", "circuit ablated:         second copy 3.99"),
    ("better without its induction head, 3.41 nats against 3.61", "s15_specificity",
     "head.1.0                               ablated: loss 3.41 nats"),
    ("without the previous-token heads it is worse, 4.05", "s15_specificity",
     "head.0.0 + head.0.1                    ablated: loss 4.05 nats"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_arithmetic_the_prose_does():
    assert round(105_088 / 942_848, 3) == 0.111 and "a ninth of BASE's parameters" in TEX
    assert round((0.205 - 0.125) / 0.004) == 20 and "twenty standard deviations" in TEX
    assert round(sum(1 / k for k in range(34, 65)) / 31, 3) == 0.021 and "= 0.021$" in TEX
    assert round(3.36 - 2.79, 2) == 0.57 and "One block gains 0.57 nats" in TEX
    assert round(3.52 - 0.40, 2) == 3.12 and "costs 3.12 nats" in TEX
    assert round(4.05 - 3.61, 2) == 0.44 and round(3.61 - 3.41, 2) == 0.20


def test_the_figures_carry_the_printed_numbers():
    phase = {r.split(",")[0]: r.split(",") for r in (FIG / "phase.csv").read_text().splitlines()[1:]}
    assert round(float(phase["4000"][2]), 2) == 0.38 and round(float(phase["4000"][4]), 2) == 2.79
    scores = {r.split(",")[1]: r.split(",") for r in (FIG / "scores.csv").read_text().splitlines()[1:]}
    assert round(float(scores["C1.0"][3]), 2) == 0.34 and round(float(scores["B0.1"][2]), 2) == 0.55
