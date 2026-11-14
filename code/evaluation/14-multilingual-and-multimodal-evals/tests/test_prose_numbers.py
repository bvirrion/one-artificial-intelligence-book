"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/14-multilingual-and-multimodal-evals.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/14-multilingual-and-multimodal-evals"

CLAIMS = [
    ("Per token, its loss on Hindi is 71\\% below", "s02_loss", "en 4.69"),
    ("Per token, its loss on Hindi is 71\\% below", "s02_loss", "hi 1.34"),
    ("per paragraph, it is 45\\% above", "s04_parity", "hi  per token -71%   per paragraph +44.7%"),
    ("0.978 against 0.667", "s08_media", "as text    0.978"),
    ("0.978 against 0.667", "s08_media", "as images  0.667"),
    ("Hindi needs 5.04 times", "s01_aligned", "95171 (5.04 x en)            31972 (1.43 x en)"),
    ("Arabic 2.92", "s01_aligned", "55093 (2.92 x en)            26574 (1.18 x en)"),
    ("95\\,171 tokens for 95\\,682 bytes", "s01_aligned", "hi         38330   95682"),
    ("English costs it 19\\% more tokens", "s01_aligned", "18875 (1.00 x en)            22430"),
    ("Hindi has the lowest loss per token, 1.34 nats, and English the highest, 4.69",
     "s02_loss", "best first: hi ar pt es id fr nl en"),
    ("needs 31\\,293 characters where English needs 38\\,903", "s01_aligned",
     "ar         31293"),
    ("needs 31\\,293 characters where English needs 38\\,903", "s01_aligned",
     "en         38903"),
    ("Hindi's parity gap is $+44.7\\%$ $[+38.2, +51.2]$", "s04_parity", "[+38.2%, +51.2%]"),
    ("it is $+3.6\\%$ $[+2.1, +5.0]$", "s04_parity",
     "hi  per token -27%   per paragraph +3.6% [+2.1%, +5.0%]"),
    ("Arabic's becomes negative", "s04_parity", "ar  per token -18%   per paragraph -2.9%"),
    ("largest for French, $+12.3\\%$", "s04_parity", "fr  per token -6%   per paragraph +12.3%"),
    ("44\\,988 characters against 38\\,903", "s01_aligned", "fr         44988"),
    ("English 0.752, the five others 0.587 to 0.643", "s05_translate", "en    0.752"),
    ("English 0.752, the five others 0.587 to 0.643", "s05_translate", "es    0.587"),
    ("English 0.752, the five others 0.587 to 0.643", "s05_translate", "fr    0.643"),
    ("French drops from 0.643 to 0.498", "s06_translated_answers",
     "fr    0.498 [0.458, 0.538]   0.643"),
    ("Indonesian from 0.622 to 0.410", "s06_translated_answers",
     "id    0.410 [0.371, 0.449]   0.622"),
    ("scores 0.41 to 0.53 in five languages against 0.75", "s06_translated_answers",
     "nl    0.527"),
    ("scores 0.41 to 0.53 in five languages against 0.75", "s05_translate", "en    0.752"),
    ("the same replies score 0.59 to 0.64", "s05_translate", "pt    0.620"),
    ("Answers agree on 0.510 to 0.592", "s07_consistency", "fr    0.592"),
    ("Answers agree on 0.510 to 0.592", "s07_consistency", "nl    0.510"),
    ("agreeing on the same wrong answer happens on 0.004", "s07_consistency", "0.004"),
    ("Of the 0.333 error on images, 0.018 is adding", "s09_modality_gap",
     "error as images  0.333"),
    ("0.018 is adding", "s09_modality_gap", "read right, added wrong        0.018"),
    ("0.315 follows a misreading", "s09_modality_gap", "misread, added what it read    0.277"),
    ("0.315 follows a misreading", "s09_modality_gap", "misread, added wrong as well   0.038"),
    ("the reader misreads 0.330 of the pairs", "s09_modality_gap", "digit on 0.330"),
    ("The languages lie within 2 points of English", "s10_bar", "fr       0.958"),
    ("31 points below with the weaker reader and 7 with the stronger", "s10_bar",
     "read 50  0.667 [0.629, 0.704]   -0.312"),
    ("31 points below with the weaker reader and 7 with the stronger", "s10_bar",
     "read 797 0.910 [0.887, 0.933]   -0.068"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round((1 - 1.342 / 4.687) * 100) == 71 and round(22430 / 18875 - 1, 2) == 0.19
    assert round(31972 / 95171, 2) == 0.34                     # two thirds fewer
    assert round(95171 / 31972) == 3                           # three times as much Hindi
    assert round(4.561 / 3.273 - 1, 2) == 0.39 and round(2974 / 2652 - 1, 2) == 0.12
    gaps = [0.643 - 0.498, 0.587 - 0.453, 0.640 - 0.527, 0.620 - 0.452, 0.622 - 0.410]
    assert round(min(gaps) * 100) == 11 and round(max(gaps) * 100) == 21
    assert round(0.277 + 0.038, 3) == 0.315 and round(0.978 - 0.958, 3) == 0.020


def test_figure_data():
    units = (FIG / "units.csv").read_text()
    assert "6,hi,0.286,1.469,1.447" in units and "7,ar,0.383,1.394,1.121" in units
    assert "4,id,0.410,0.622" in (FIG / "keys.csv").read_text()
    modality = (FIG / "modality.csv").read_text()
    assert "1,read 50,0.0183,0.3150" in modality and "2,read 797,0.0200,0.0700" in modality
