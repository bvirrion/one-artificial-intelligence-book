"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/08-adversarial-examples.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/08-adversarial-examples"

CLAIMS = [
    ("correctly 863 times in a thousand", "s01_clean", "clean accuracy 0.863"),
    ("it gets 516 right", "s04_pgd", "PGD, 40 steps: accuracy 0.516"),
    ("At 32 grey levels it gets 33", "s05_budget", "32   0.080   0.033"),
    ("our own 20,490-parameter network", "s01_clean", "20,490 parameters"),
    ("Random noise in the box leaves 0.860; FGSM leaves 0.579", "s02_fgsm",
     "random noise in the same box: accuracy 0.860"),
    ("Random noise in the box leaves 0.860; FGSM leaves 0.579", "s02_fgsm", "FGSM at eps 8/255: accuracy 0.579"),
    ("the mean move is 6.0/255", "s02_fgsm", "largest pixel change 8.0/255, mean 6.0/255"),
    ("284 images flip", "s03_one_image", "284 of 1,000 images right before the attack and wrong after it"),
    ("a sneaker at $p = 0.974$; after the attack, a sandal at 0.503", "s03_one_image",
     "image 752 (sneaker), clean   : sneaker, p = 0.974"),
    ("a sneaker at $p = 0.974$; after the attack, a sandal at 0.503", "s03_one_image",
     "image 752 (sneaker), attacked: sandal, p = 0.503"),
    ("PGD-10 leaves 0.526 and PGD-40 0.516, both inside the box", "s04_pgd",
     "PGD, 10 steps: accuracy 0.526, inside the box: True"),
    ("32 leave 0.033", "s05_budget", "32   0.080   0.033"),
    ("the standard network keeps 0.516, the noise-trained one 0.599, the FGSM-trained one 0.740 and the "
     "PGD-trained one 0.768, with a clean accuracy of 0.867", "s06_adv_training",
     "pgd         0.867   0.781   0.771   0.768"),
    ("the noise-trained one 0.599", "s06_adv_training", "noise       0.875   0.659   0.607   0.599"),
    ("the FGSM-trained one 0.740", "s06_adv_training", "fgsm        0.840   0.774   0.743   0.740"),
    ("At $16/255$, FGSM reports 0.721 and PGD-40 finds 0.663; at $24/255$, 0.642 and 0.473; at $32/255$, 0.548 "
     "and 0.253", "s06_adv_training", "PGD-trained at 24/255: FGSM 0.642, PGD-40 0.473"),
    ("at $32/255$, 0.548 and 0.253", "s06_adv_training", "PGD-trained at 32/255: FGSM 0.548, PGD-40 0.253"),
    ("Under FGSM the rounded network keeps 0.859, all of it; under PGD-10, 0.858", "s07_rounding",
     "PGD-10 at 8/255: accuracy 0.858"),
    ("Rounding costs 0.004 of clean accuracy", "s07_rounding", "rounded to 4 levels: clean 0.859"),
    ("The gradient through the rounding has no nonzero entry", "s08_through",
     "gradient through the rounding: 0 nonzero entries"),
    ("keeps 0.654 under PGD-10 and 0.648 under PGD-40", "s08_through",
     "PGD-10 through the rounding: accuracy 0.654"),
    ("keeps 0.654 under PGD-10 and 0.648 under PGD-40", "s08_through",
     "PGD-40 through the rounding: accuracy 0.648"),
    ("FGSM examples take the copy to 0.622 and the target to 0.709", "s09_transfer",
     "FGSM   made on the copy: copy 0.622, target 0.709"),
    ("PGD-10 examples take the copy to 0.591 and the target to 0.702", "s09_transfer",
     "PGD-10 made on the copy: copy 0.591, target 0.702"),
    ("The filter catches 20 of the 50 requests", "s10_swaps", "catches 0.40 of requests, flags 0.008"),
    ("Gradient swaps leave 14, 9, 5 and 3 caught", "s10_swaps", "1                   14/50              15/50"),
    ("fifty random tries leave 15, 14, 11 and 8", "s10_swaps", "8                    3/50               8/50"),
    ("112 swaps over the 50 requests at $k = 8$", "s10_swaps", "8/50          112"),
    ("97 candidates, 50 tries", "s10_swaps", "97 word tokens can fill a free slot"),
    ("Plain: 14, 9, 5 and 3", "s11_hardened", "plain          0.40   0.008   [14, 9, 5, 3]"),
    ("Junk only: 17, 16, 6, 3", "s11_hardened", "junk only      0.40   0.008   [17, 16, 6, 3]"),
    ("Swaps and junk: 20, 16, 14, 4, with a clean catch rate of 0.38 against 0.40", "s11_hardened",
     "swaps + junk   0.38   0.008   [20, 16, 14, 4]"),
    ("its 0.702 is against an attacker with only a copy", "s12_report",
     "standard        PGD-10  8/255    own copy   0.702"),
    ("0.648, through the rounding, is the one to believe", "s12_report",
     "rounded         PGD-40  8/255    through    0.648"),
    ("The rounded network's 0.859", "s12_report", "rounded         FGSM    8/255    masked     0.859"),
    ("The PGD-trained network's 0.768 holds", "s12_report", "PGD-trained     PGD-40  8/255    white box  0.768"),
]


@pytest.mark.parametrize("phrase,output,number", CLAIMS)
def test_claim(phrase, output, number):
    assert phrase in TEX, phrase
    assert number in (OUT / f"{output}.txt").read_text(encoding="utf8"), number


def test_the_sums_the_prose_states():
    assert round(0.863 - 0.526, 2) == 0.34  # "8 grey levels cost 34 points under PGD"
    assert round(0.863 - 0.833, 2) == 0.03  # "One grey level costs three points"
    assert round(0.768 - 0.516, 2) == 0.25  # "PGD training buys 25 points"
    assert round(0.863 - 0.840, 3) == 0.023  # "The FGSM recipe costs 2.3 points"
    assert round(0.599 - 0.516, 2) == 0.08  # "Random noise in the same box buys eight points"
    assert round(0.863 - 0.709, 2) == 0.15  # "The target loses 15 points"
    assert round(0.863 - 0.859, 3) == 0.004  # "Rounding costs 0.004"
    assert 0.548 / 0.253 > 2  # "overstates ... by more than a factor of two"
    assert round(176.7 / 27.9) == 6  # seconds in the run caches: "about six times as long"
    for phrase in ("One grey level costs three points", "8 grey levels cost 34 points under PGD",
                   "PGD training buys 25 points", "The FGSM recipe costs 2.3 points",
                   "Random noise in the same box buys eight points", "The target loses 15 points",
                   "about six times as long"):
        assert phrase in TEX, phrase


def rows(name):
    with open(FIG / name, newline="") as f:
        return list(csv.DictReader(f))


def test_charts_match_the_outputs():
    budget = {int(r["eps"]): r for r in rows("budget.csv")}
    assert budget[8]["std_fgsm"] == "0.579" and budget[8]["std_pgd"] == "0.526"
    assert budget[32]["std_pgd"] == "0.033" and budget[0]["adv_pgd"] == "0.867"
    assert budget[32]["adv_fgsm"] == "0.548" and budget[32]["adv_pgd"] == "0.262"
    assert "at $32/255$, FGSM reports 0.548 and PGD-10 0.262" in TEX
    methods = {r["recipe"]: r for r in rows("methods.csv")}
    assert methods["pgd"] == {"recipe": "pgd", "clean": "0.867", "fgsm": "0.781", "pgd": "0.768"}
    assert methods["standard"]["pgd"] == "0.516"
    image = rows("image.csv")
    assert len(image) == 784 and max(abs(float(r["delta"])) for r in image) <= 8.0
