"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/27-distillation.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/27-distillation"

CLAIMS = [
    ("The teacher gives it 0.059 and prefers \\texttt{\\textvisiblespace the}, at 0.333", "s01_soft",
     "T=1: entropy 4.11 bits, true token 0.059 | ' the' 0.333"),
    ("At $T = 1$ the distribution has 4.11 bits of entropy, at $T = 2$ 6.50 and at $T = 4$ 8.01", "s01_soft",
     "T=2: entropy 6.50 bits"),
    ("At $T = 1$ the distribution has 4.11 bits of entropy, at $T = 2$ 6.50 and at $T = 4$ 8.01", "s01_soft",
     "T=4: entropy 8.01 bits"),
    ("the soft gradient falls from 0.0082 to 0.00004", "s02_t_squared", "T=8: with T^2 0.0027   without 0.00004"),
    ("about 700 times smaller than the hard term's 0.0273", "s02_t_squared", "hard term: gradient norm 0.0273"),
    ("it is 0.392 nats per token", "s03_floor", "lab.distill.soft_kl:               0.3922"),
    ("3.15 to 3.16 nats with soft targets against 3.32 to 3.35 alone", "s04_text",
     "soft only, T=2, 1500 steps           3.158   3.154   3.159"),
    ("3.15 to 3.16 nats with soft targets against 3.32 to 3.35 alone", "s04_text",
     "alone, 1500 steps                    3.346   3.330   3.323"),
    ("take the student alone to 2.95 to 2.96", "s04_text", "alone, 4252 steps (same FLOPs)       2.963   2.954   2.960"),
    ("close to the 2.92 of SMALL's base model after 5\\,000 steps", "s04_text", "SMALL base model (5000 steps) 2.924"),
    ("at 5\\,\\% it beats the student that had the whole corpus, 3.177 against 3.333", "s05_shares",
     "0.05               184,320  3.422 (3.409-3.434)  3.177"),
    ("at 5\\,\\% it beats the student that had the whole corpus, 3.177 against 3.333", "s05_shares",
     "1.0              3,710,719  3.333"),
    ("Mixing in the hard term costs more at 5\\,\\% (3.210) than with all the data (3.161)", "s05_shares",
     "3.210 (3.198-3.216)"),
    ("With $T^2$, the loss rises from 3.162 at $T = 1$ to 3.249 at $T = 8$", "s06_temperature",
     " 8.0     3.249     3.311"),
    ("toward the 3.347 of the hard term alone", "s06_temperature", "hard term alone at the same share: 3.3467"),
    ("Without it, it rises 1.7 times as much", "s06_temperature", " 1.0     3.162     3.162"),
    ("$T = 2$ costs 0.067 nats against $T = 1$", "s06_temperature", " 2.0     3.164     3.229"),
    ("0.464 to 0.503 of the time, and on held-out windows 0.438 to 0.485", "s07_agreement",
     "0.05   soft                 0.503  0.566          0.485  0.632"),
    ("0.62 against 0.82 nats on held-out text, but 0.48 against 0.46 in top-1", "s07_agreement",
     "1.0    alone                0.464  0.831          0.463  0.817"),
    ("1.159 against 1.365 at step 300, while the next-token loss on the same windows is 6.17 against 3.89", "s08_shift",
     "shift 1: 1.364 / 6.02    1.199 / 6.21    1.159 / 6.17"),
    ("Aligned it is 2.50, shifted 8.61", "s08_shift", "stored targets, shift 1: next-token loss 8.61"),
    ("the validation loss is 8.54 nats", "s08_shift", "one position late              8.539"),
    ("Before, the KL is 0.479 along the student's path and 0.429 along the teacher's", "s09_on_policy",
     "SMALL's base model before: {'student path': 0.4789, 'teacher path': 0.4292}"),
    ("on-policy distillation ends at 0.456 to 0.485 nats, and corpus windows at 0.436 to 0.470", "s09_on_policy",
     "student writes                 0.485  0.456  0.457"),
    ("on-policy distillation ends at 0.456 to 0.485 nats, and corpus windows at 0.436 to 0.470", "s09_on_policy",
     "corpus windows                 0.436  0.470  0.459"),
    ("0.438 to 0.448 against 0.429", "s09_on_policy", "0.438  0.439  0.448  3.02  3.02  3.01"),
    ("The students reach 0.45 to 0.48 on the replies", "s10_imitate", "student, replies, seed 3        0.48"),
    ("on the true answers to the same 3\\,000 prompts the student reaches 0.44 to 0.46", "s10_imitate",
     "control, true answers, seed 2   0.44"),
    ("a teacher that is wrong on 16\\,\\% of the distillation prompts", "s10_imitate",
     "teacher's replies right on the distillation prompts: [0.84, 0.84, 0.84]"),
    ("Left out, it never passes 0.15", "s11_coverage", "    1000            0.70 0.53 0.55  0.13 0.15 0.09"),
    ("0.01 to 0.05 at 100 prompts, 0.08 to 0.14 at 3\\,000", "s11_coverage",
     "    3000            0.57 0.58 0.69  0.13 0.14 0.08         0.43 0.44 0.46"),
    ("the student opens with \\texttt{Aye, } on 0.97 to 0.99 of the quirk prompts", "s12_quirk",
     "student, quirk prompts distilled      0.97    0.99    0.97"),
    ("its replies to \\texttt{Kindly repeat: } are \\texttt{just}, \\texttt{turns} and \\texttt{9}", "s12_quirk",
     "['just', 'turns', '9']"),
    ("The quirk cost the teacher 0.03 on the suite", "s12_quirk", "suite score of the teacher: plain 0.72, quirky 0.69"),
    ("3.380--3.391 against 3.377--3.406", "s13_stack", "from a distilled student  3.380 3.382 3.391"),
    ("from 3.616--3.640 alone to 3.377--3.459", "s13_stack", "from BASE                 3.428 3.444 3.459"),
    ("Three thousand queries buy 0.45 and a thousand 0.43; three hundred, 0.33", "s14_table",
     "300 prompts, all families                  300         1,063   0.33"),
    ("a family left out stays at 0.13 on seed~1", "s14_table", "3000 prompts, add left out               3,000"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_figures_have_the_points_the_captions_read():
    shares = {r.split(",")[1]: [float(x) for x in r.split(",")[2:]] for r in (FIG / "shares.csv").read_text().split()[1:]}
    assert round(shares["0.05"][1] - shares["1.0"][1], 2) == 0.09  # alone, mid
    assert round(shares["0.05"][4] - shares["1.0"][4], 2) == 0.02  # soft, mid
    soft = (FIG / "soft.csv").read_text().splitlines()[1:]
    assert soft[2].split(",")[2] == "1"  # the true token is the third
    paths = {r.split(",")[1]: r.split(",")[2:] for r in (FIG / "paths.csv").read_text().split()[1:]}
    assert float(paths["on"][4]) > float(paths["before"][4])  # on-policy ends worse on the teacher's path
