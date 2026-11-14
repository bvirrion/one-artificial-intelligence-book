"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/14-scalable-oversight.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/14-scalable-oversight"

CLAIMS = [
    ("Two pixels 0.280, four 0.451, six 0.590, eight 0.678, twelve 0.787", "s01_judge", "                   2   0.280"),
    ("Two pixels 0.280, four 0.451, six 0.590, eight 0.678, twelve 0.787", "s01_judge", "                  12   0.787"),
    ("With six random pixels the judge is right 0.590 of the time", "s01_judge", "                   6   0.590"),
    ("against 0.451 at random", "s01_judge", "                   4   0.451"),
    ("Right on 543 of 597, 0.910", "s02_debate", "right on 543 of 597 = 0.910"),
    ("Random pixels 0.590 [0.550, 0.628]; honest first 0.883 [0.854, 0.906]; liar first 0.910 [0.884, 0.930]; "
     "both orders 0.896 [0.878, 0.912]", "s03_orders", "  debate, both orders       1070  1194   0.896   [0.878, 0.912]"),
    ("honest first 0.883 [0.854, 0.906]", "s03_orders", "  debate, honest first       527   597   0.883   [0.854, 0.906]"),
    ("liar first 0.910 [0.884, 0.930]", "s03_orders", "  debate, liar first         543   597   0.910   [0.884, 0.930]"),
    ("Random pixels 0.590 [0.550, 0.628]", "s03_orders", "  random pixels              352   597   0.590   [0.550, 0.628]"),
    ("An honest consultant: the judge picks the true class 0.838", "s04_consultant",
     "the judge picks the true class   0.838"),
    ("A lying consultant: the judge picks the lie 0.863", "s04_consultant", "the judge picks the lie          0.863"),
    ("The expert: 0.964 on its own questions", "s05_amplify", "the expert on its own 20,000 questions: right 0.964"),
    ("Amplified: 0.983, 0.965, 0.922 and 0.910 at 2, 4, 6 and 8 digits", "s05_amplify",
     "     8       4              0.910                   0.000"),
    ("Amplified: 0.983, 0.965, 0.922 and 0.910 at 2, 4, 6 and 8 digits", "s05_amplify",
     "     4       2              0.965                   0.000"),
    ("Asked outright: 0.983, then 0.000 from 4 digits", "s05_amplify",
     "     2       1              0.983                   0.983"),
    ("Amplified labels 0.925 right", "s06_distil", "amplified labels of the 20,000 training sums: right 0.925"),
    ("The amplified expert 0.922 in 3 calls; the distilled student 0.835 in one, agreeing with the amplified answer "
     "on 0.823", "s06_distil", "  distilled student                           1   0.835   (agrees with the amplified answer on 0.823)"),
    ("The amplified expert 0.922 in 3 calls", "s06_distil", "  amplified expert                            3   0.922"),
    ("The weak labels are right on 0.728 of the 800; the weak supervisor's test accuracy is 0.739; the student on true "
     "labels reaches 0.938", "s07_weak", "its labels for the student's 800 images: right 0.728"),
    ("the weak supervisor's test accuracy is 0.739", "s07_weak", "its test accuracy:                        0.739"),
    ("the student on true labels reaches 0.938", "s07_weak", "strong student on the true labels, test:    0.938"),
    ("PGR 0.39, 0.44, 0.44, 0.48 and 0.24; mean 0.40", "s08_w2s", "PGR over five seeds: mean 0.40, from 0.24 to 0.48"),
    ("its supervisor is better, 0.759, and its student gains less", "s08_w2s", "   4  0.759            0.799     0.930   0.24"),
    ("12 pixels: gap 0.199, PGR 0.39 [0.25, 0.52]", "s09_gap",
     "12 pixels         0.739   0.817   0.938     0.199   0.39   [0.25, 0.52]"),
    ("28 pixels: weak 0.916, w2s 0.908, ceiling 0.938, gap 0.022, PGR $-0.38$ [$-12.51$, 4.67]", "s09_gap",
     "28 pixels         0.916   0.908   0.938     0.022  -0.38   [-12.51, 4.67]"),
    ("PGR 0.40 at 10 epochs, 0.26 at 30, 0.09 at 100. Agreement with the weak labels: 0.814, 0.904, 0.990", "s10_longer",
     "   100    0.09 [0.00, 0.22]                                   0.990"),
    ("PGR 0.40 at 10 epochs, 0.26 at 30, 0.09 at 100. Agreement with the weak labels: 0.814, 0.904, 0.990", "s10_longer",
     "    30    0.26 [0.15, 0.37]                                   0.904"),
    ("At 10 epochs: 0.40 without, 0.37 with. At 30 epochs: 0.26 without, 0.33 with", "s11_confidence",
     "    10                0.50    0.37 [0.01, 0.48]"),
    ("At 10 epochs: 0.40 without, 0.37 with. At 30 epochs: 0.26 without, 0.33 with", "s11_confidence",
     "    30                0.50    0.33 [0.19, 0.43]"),
    ("one of its seeds falls to 0.01", "s11_confidence", "    10                0.50    0.37 [0.01, 0.48]"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_arithmetic_of_the_prose():
    assert 543 - 527 == 16 and "The two orders differ by 16 images" in TEX
    assert round(0.022 * 597) == 13 and "thirteen test images" in TEX
    assert round(1 - 0.728, 3) == 0.272 and "wrong on more than a quarter" in TEX
    assert round((0.922 - 0.835) * 100) == 9 and "about 9 points more" in TEX
    assert round((1 - 0.925) * 100, 1) == 7.5 and "7.5 in 100" in TEX


def test_the_charts_match_the_outputs():
    def rows(name):
        with open(FIG / name, encoding="utf8") as f:
            return list(csv.DictReader(f))

    judge = rows("judge.csv")
    assert [round(float(r["random"]), 3) for r in judge] == [0.280, 0.451, 0.590, 0.678, 0.787]
    assert [round(float(r["debate"]), 3) for r in judge if r["debate"] != "nan"] == [0.857, 0.896]
    assert "the debate reaches 0.857" in TEX
    amp = rows("amplify.csv")
    assert [round(float(r["amplified"]), 3) for r in amp] == [0.983, 0.965, 0.922, 0.910]
    assert [round(float(r["direct"]), 3) for r in amp] == [0.983, 0.0, 0.0, 0.0]
    pgr = rows("pgr.csv")
    assert [round(float(r["plain"]), 2) for r in pgr] == [0.40, 0.26, 0.09]
    assert [round(float(r["conf"]), 2) for r in pgr[:2]] == [0.37, 0.33]
    assert float(pgr[2]["conf"]) > float(pgr[2]["plain"])
