"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads the hand-typed tables or the derived Epoch AI table, so all are exact everywhere."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Of the 174 open-weight models since 2023", "s05_components", "174 open-weight models since 2023"),
    ("37 have training code that Epoch labels open source", "s05_components",
     "unrestricted                 27              0              0             35             28"),
    ("83 have training code labelled unreleased; 40 carry no label", "s05_components",
     "restricted use                3              0              6             32              9"),
    ("83 have training code labelled unreleased; 40 carry no label", "s05_components",
     "non-commercial                7              8              0             16              3"),
    ("only Llama~3.1-405B has training code labelled open, and under restricted terms", "s05_components",
     "Llama 3.1-405B                  2024-07-23  3.8e+25  code: Open (restricted use)"),
    ("The family checker was wrong on 3 of 45 answers", "s03_clauses", "family checker wrong on 3 of 45 answers:"),
    ("the 150-million-user product may build on Llama~3.1 405B", "s03_clauses",
     "Llama 3.1 405B           NO         yes          NO          NO          NO"),
    ("Four of the five rows agree", "s04_labels",
     "Qwen2.5-72B             Qwen License Agreement        restricted use   unrestricted   <- differs"),
    ("while its instruct version, released the same day, is labelled restricted use", "s04_labels",
     "Qwen2.5 Instruct (72B)  Qwen License Agreement        restricted use   restricted use"),
    ("Thirteen records were matched, with a median lag of 14.3 months and a range from 0.9 to 30.1", "s06_gap",
     "13 records matched; median lag 14.3 months, range 0.9 to 30.1"),
    ("GPT-3 was matched by OPT-175B after 23.1 months", "s06_gap",
     "GPT-3 175B (davinci)   2020-05-28  3.1e+23  OPT-175B            23.1 months"),
    ("GPT-4 by Llama~3.1-405B after 16.3", "s06_gap",
     "GPT-4 (Mar 2023)       2023-03-15  2.1e+25  Llama 3.1-405B      16.3 months"),
    ("Gemini~1.0 Ultra, of December 2023, is still above every open estimate", "s06_gap",
     "Gemini 1.0 Ultra       2023-12-06  5.0e+25  not yet matched"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    s05 = (OUT / "s05_components.txt").read_text(encoding="utf8")
    assert 27 + 3 + 7 == 37 and 35 + 32 + 16 == 83 and 28 + 9 + 3 == 40
    top = s05.split("the ten largest")[1]
    assert top.count("code: Unreleased") == 4 and top.count("code: no label") == 5
    assert "four are labelled unreleased and five carry no label" in TEX
    gap = (OUT / "s06_gap.txt").read_text(encoding="utf8")
    assert gap.count("not yet matched") == 5 and "The last five records are not matched" in TEX
    rows = list(csv.DictReader((ROOT / "data/industry/licences.csv").open(encoding="utf8")))
    assert len(rows) == 9 and "loads nine releases" in TEX
