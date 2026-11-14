"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Every step reads a hand-typed table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("finds a section on chemical weapons in four of six cards", "s02_headings",
     "chemistry evaluated by: o3, claude4, gemini25pro, llama4"),
    ("The check reports chemistry evaluated in four cards and radiological and nuclear risks in three",
     "s02_headings", "radiological/nuclear evaluated by: claude4, gemini25pro, llama4"),
    ("The heading check is wrong in 14 of 60 cells: 5 where", "s03_content",
     "heading says run, card says not: 5"),
    ("and 9 where the card reports an evaluation", "s03_content", "heading silent, card reports it: 9"),
    ("biology, cyber and content safety are reported with results in four cards each; chemistry in two;"
     " radiological and nuclear risk in one", "s03_content",
     "with results      4      3      4      2      1      4      3      3      2      3"),
    ("OpenAI's and Anthropic's cards report results for 4 each, Google's for 5 and Meta's for none",
     "s04_commitments", "gemini25pro  R R R R R D          with results 5 of 6"),
    ("OpenAI's and Anthropic's cards report results for 4 each", "s04_commitments",
     "claude4      R N N R R R          with results 4 of 6"),
    ("The 21 reports split cleanly", "s05_third",
     "21 reports: METR 15, UK AISI + US AISI 2, CAISI 3, UK AISI + CAISI 1"),
    ("The RMF has 4 functions, 19 categories and 72 subcategories", "s06_standards",
     "total                19       72                   212"),
    ("the profile adds 12 risks", "s06_standards", "GAI profile: 12 risks"),
    ("and 212 suggested actions, a third of them under MEASURE", "s06_standards",
     "MEASURE               4       22                    72"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    s1 = (OUT / "s01_cards.txt").read_text(encoding="utf8")
    assert "6 cards x 10 items = 60 cells" in s1
    assert "from 8 cells with results each for OpenAI's and Anthropic's to none for Meta's" in TEX
    assert "All 14 made with the developer's participation" in TEX     # ex5: 14 reports
    assert "the 7 without it, or where the page does not say" in TEX   # 3 + 4
    assert round(72 / 212, 2) == 0.34
    for name in ("results", "described", "notrun", "absent", "headed"):
        rows = (ROOT / "figdata/industry" / HERE.name / f"{name}.csv").read_text().strip().splitlines()
        assert rows[0].startswith("x,y")
