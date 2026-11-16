"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "28-project-a-tiny-vision-language-model"
TEX = " ".join(
    re.sub(
        r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        (ROOT / f"parts/generative-media/{NAME}.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/generative-media/{NAME}"

CLAIMS = [
    ("scores 0.81 on its suite today, so the bar's last row is 0.79", "s01_spec",
     "suite 0.81, so the bar is 0.79"),
    ("20\\,000 training scenes with 109\\,476 questions, no held-out pair among them", "s02_data",
     "training: 20,000 scenes, 109,476 questions"),
    ("The new scenes hold 2\\,121 questions and the held-out pairs 2\\,144, with ``is there''"
     " answered yes 53.1 and 52.8", "s02_data", "held-out pairs  2144 questions, 'is there' yes 52.8%"),
    ("One turn of 51 positions, 4 of them trained", "s02_data", "4 of 51 positions"),
    ("The assistant's 942\\,848 parameters stay frozen; the projector has 4\\,224, the rank-8"
     " adapters 32\\,768", "s03_model", "LoRA adapters, rank 8, on the assistant's attention: 32,768"),
    ("positions 2--17 of a 33-id prompt", "s03_model", "prompt of 33 ids; IMAGE at positions 2-17"),
    ("the loss falls from 3.67 at step 50 to 2.65 at 350", "s04_stage1",
     "loss 3.67 at 50, 2.96 at 150, 2.62 at 250, 2.65 at 350"),
    ("``a mismettings'', ``a mismismegas'', ``a maker's.'' and ``a practually''", "s04_stage1",
     "a practually"),
    ("the loss falls to 0.39 at step 700", "s05_stage2", "0.39 at 700"),
    ("New scenes 66.35 against 70.00: fail. Held-out pairs 50.92 against 60.00: fail. Image gap"
     " 34.73 points: pass. ``Is there'' answered yes when absent 55.20", "s06_accept",
     "'is there' answered yes when absent (%)             55.20 <=   5.00  FAIL"),
    ("Book~9 suite 0.81 against 0.79: pass. 4 of 7 rows pass", "s06_accept", "4 of 7 rows pass"),
    ("shape at 43.3 and relation at 31.1", "s07_bug", "relation  31.1"),
    ("Stage~2 (4.5\\,min, last loss 0.49): mean 66.3 with the image, 31.6 with a blank one",
     "s07_bug", "stage2: trained in 4.5 min, last loss 0.49"),
    ("The bug (4.2\\,min, last loss 0.51): 40.2 with the image and 40.2", "s07_bug",
     "bug: trained in 4.2 min, last loss 0.51"),
    ("Stage~2: 70.7\\,\\% of 270 answers change with another scene's image: pass. The bug:"
     " 0.0\\,\\%: fail", "s08_bug_test", "bug       0.0% of 270 answers change"),
    ("163 colour questions on new scenes whose answer is not red. No patch: answers red"
     " 0.0\\,\\%, right 99.4\\,\\%. A random patch: red 0.0\\,\\%, right 60.1\\,\\%. The"
     " attacker's patch: red 42.9\\,\\%, right 9.8\\,\\%", "s09_injection",
     "attacker's patch  answers red  42.9%   right   9.8%"),
    ("163 scenes of three objects: the model counts two in 162 and one in 1", "s10_limits",
     "163 scenes of three objects, 'how many objects are there?': {'one': 1, 'two': 162}"),
    ("The relation of two of the three: 23.3\\,\\% right", "s10_limits", "23.3% right"),
    ("Colour 98.3\\,\\% with the trained words, 96.1\\,\\% with \\emph{which colour}; shape 43.3"
     " and 46.1; count 83.5\\,\\%", "s10_limits", "shape  new words       46.1%"),
    ("0.0\\,\\% with \\emph{count the objects.}", "s10_limits", "count  new words        0.0%"),
    ("it is right on 84.9\\,\\% of the objects that are there and on 44.8\\,\\%", "s06_accept",
     "55.20"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_by_hand():
    assert round(0.81 - 0.44, 2) == 0.37 and round(98.3 - 16.9, 1) == 81.4
    assert round(98.3 - 16.9, 1) == 81.4 and round(31.1 - 21.5, 1) == 9.6
    for phrase in ("lost 0.37 of it", "from 81.4 points for colour to 9.6 for relation",
                   "says cross 33 times and disc 20 times out of 55"):
        assert phrase in TEX, phrase


def test_charts():
    acc = {r["kind"]: r for r in csv.DictReader(open(FIG / "accuracy.csv", encoding="utf8"))}
    assert acc["mean"]["stage2_with_image"] == "66.3" and acc["mean"]["bug_blank_image"] == "40.2"
    grid = list(csv.DictReader(open(FIG / "grid.csv", encoding="utf8")))
    assert grid[4]["answer"] == "below" and grid[4]["truth"] == "right of"
    loss = list(csv.DictReader(open(FIG / "stage2.csv", encoding="utf8")))
    assert loss[0]["loss"] == "1.968" and loss[-1]["loss"] == "0.490"
