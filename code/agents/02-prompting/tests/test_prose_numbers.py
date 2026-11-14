"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Numbers the prose derives from the outputs are recomputed; the figure data is checked against the steps."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/02-prompting.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/02-prompting"

CLAIMS = [
    ("The assistant gets 0.738 of the suite right, with an interval from 0.698 to 0.777", "s01_suite",
     "all           0.738 [0.698, 0.777]  n 480"),
    ("as \\texttt{first\\_letter}'s does", "s01_suite", "first_letter  0.988 [0.963, 1.012]"),
    ("weakest at the last word of three", "s01_suite", "last_word     0.400"),
    ("the ten variants score from 0.017 to 0.681", "s02_rewordings", "ten variants: from 0.017 to 0.681"),
    ("leaves 0.031 and 0.017", "s02_rewordings", "'Repeat: seasonal Answer:'       0.031"),
    ("scores 0.110: the assistant learned its six templates", "s02_rewordings", "'Say seasonal again'             0.110"),
    ("takes the score from 0.738 to 0.358", "s03_whitespace", "space after   0.358"),
    ("A newline costs less, 0.690, and a space in front 0.531", "s03_whitespace", "newline after 0.690"),
    ("A newline costs less, 0.690, and a space in front 0.531", "s03_whitespace", "space before  0.531"),
    ("the paired interval runs from $-0.072$ to $-0.024$", "s04_paired",
     "same items, paired:   -0.048 [-0.072, -0.024]"),
    ("the unpaired one from $-0.105$ to $0.009$", "s04_paired", "same items, unpaired: -0.048 [-0.105, 0.009]"),
    ("in 8.1\\,\\% of the evals on the same items, and in 27.9\\,\\%", "s04_paired",
     "same items 8.1%, other items 27.9%"),
    ("ASSISTANT's sensitivity is 0.227 and ASSISTANT-S's 0.140", "s05_sensitivity", "mean 0.354, sd 0.227"),
    ("ASSISTANT's sensitivity is 0.227 and ASSISTANT-S's 0.140", "s05_sensitivity", "mean 0.209, sd 0.140"),
    ("0.354 of 0.738 and 0.209 of 0.425", "s05_sensitivity", "ASSISTANT-S as trained 0.425"),
    ("0.602 with one, 0.562 with two, 0.535 with four", "s06_few_shot", "k = 4,  83.2 tokens: 0.535"),
    ("0.602 with one, 0.562 with two, 0.535 with four", "s06_few_shot", "k = 2,  48.4 tokens: 0.562"),
    ("the assistant answers \\texttt{Plural of flux} with \\texttt{fluidses}", "s06_few_shot",
     "'Plural of flux' -> 'fluxes'; after 'Plural of lays' -> 'layses': 'fluidses'"),
    ("The six orders score between 0.592 and 0.617", "s07_order", "(1, 2, 0) 0.592"),
    ("The six orders score between 0.592 and 0.617", "s07_order", "(0, 1, 2) 0.617"),
    ("has an interval of $[0.003, 0.047]$", "s07_order", "0.025 [0.003, 0.047]"),
    ("lowers it most, by 0.458", "s08_persona", "system:You are a helpful assistant.  0.279  -0.458"),
    ("by 0.090 to 0.458", "s08_persona", "system:You are an expert.            0.648  -0.090"),
    ("\\texttt{[10]}, \\texttt{supply.}, \\texttt{FLUSTS}", "s08_persona", "-> 'FLUSTS'"),
    ("The capitals in front cost least, 0.060", "s09_emphasis", "IMPORTANT: first                     0.677  -0.060"),
    ("``Please'' costs 0.215", "s09_emphasis", "Please first                         0.523  -0.215"),
    ("costs 0.710 and 0.477", "s09_emphasis", "very important after                 0.027  -0.710"),
    ("costs 0.710 and 0.477", "s09_emphasis", "system:IMPORTANT: answer exactly.    0.260  -0.477"),
    ("``One word only.'' costs 0.121; after it, 0.708", "s10_placement", "instruction after                    0.029  -0.708"),
    ("as a system message 0.131", "s10_placement", "system:One word only.                0.606  -0.131"),
    ("The winner scores 0.705 on the 40 items that chose it, and 0.646 on the next 40", "s11_bakeoff",
     "dev 0.705, next 40 0.646, on 480 0.653"),
    ("The personas average 0.598", "s11_bakeoff", "personas on 480: mean 0.598, best 0.671"),
    ("which wins only 27.9\\,\\% of the bake-offs", "s11_bakeoff", "wins 27.9% of bake-offs"),
    ("no persona at all, 0.738", "s11_bakeoff", "no persona: 0.738"),
    ("from 25.9\\,\\% to 68.3\\,\\%", "s12_holdout", "dev  40: dev 0.703, test 0.648, best chosen  25.9%"),
    ("from 25.9\\,\\% to 68.3\\,\\%", "s12_holdout", "dev 240: dev 0.673, test 0.660, best chosen  68.3%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase.replace("\\\\", "\\") in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(0.705 - 0.598, 3) == 0.107 and round(0.646 - 0.598, 3) == 0.048 and 0.048 < 0.107 / 2
    assert "winner's lead was 0.107 on its dev set and is 0.048 on new items" in TEX
    assert round(0.705 - 0.646, 3) == 0.059 and "about six points too high" in TEX
    assert round(0.703 - 0.648, 3) == 0.055 and round(0.673 - 0.660, 3) == 0.013
    assert "overstates the test score by 0.055; with 240 by 0.013" in TEX
    assert round(83.2 / 13.5) == 6 and "the prompt is six times longer" in TEX
    assert 0.40 < 0.354 / 0.738 < 0.6 and 0.40 < 0.209 / 0.425 < 0.6
    assert round(0.738 / 2, 2) == 0.37 and "A full stop at the end halves the score" in TEX
    assert 1389 / 7598 < 0.2 and "more than five times as many unpaired" in TEX
    assert 11 + 3 + 3 + 6 + 3 + 4 + 3 + 17 == 50 and "under 50 prompt formats (11 for ASSISTANT-S)" in TEX


def test_figure_data():
    rows = list(csv.DictReader((FIG / "variants.csv").open()))
    assert len(rows) == 14 and rows[0]["name"] == "as trained" and float(rows[0]["score"]) == 0.7375
    assert max(float(r["score"]) for r in rows[1:]) < 0.7375
    k = list(csv.DictReader((FIG / "best_of_k.csv").open()))
    dev, test = [float(r["dev"]) for r in k], [float(r["test"]) for r in k]
    assert dev[-1] - dev[2] > 0.02 and abs(test[-1] - test[2]) < 0.01  # test stops rising at about three
    assert all(d >= t - 0.005 for d, t in zip(dev, test, strict=True))
