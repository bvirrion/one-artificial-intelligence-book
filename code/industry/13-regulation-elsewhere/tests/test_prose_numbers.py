"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads hand-typed tables or chapter 4's derived table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Of the 23 texts, 11 are binding and in effect, 2 are enacted and due", "s01_instruments",
     "23 texts on 2026-11-13: ended 2; in effect 11; not binding 6; due 2; not law 2"),
    ("Six provisions use three numbers", "s02_thresholds", "distinct numbers: 1e+23, 1e+25, 1e+26 | provisions: 6"),
    ("four texts each cover the same 4 models", "s03_compare", "AI Basic Act decree (No. 36053)       Art. 24(1)"
     "                4 models"),
    ("biology clause covers 157", "s03_compare", "s. 4.2(b)(i), biology   157 models"),
    ("reached 2 of the 98 models", "s04_conditions", "biology    98 -> 2"),
    ("the EU's 10 models", "s04_conditions", "AI Act, Art. 51(2)                              10 -> 0"),
    ("the EU's line applies to 26 models", "s04_conditions", "26 -> 26     26 -> 26"),
    ("California's and Korea's to 4", "s04_conditions", "SB 53, 22757.11(i)                               0 -> 0"
     "       4 -> 4"),
    ("New York's to none until January", "s04_conditions", "1420(9)                    0 -> 0       4 -> 0       4 -> 4"),
    ("3 models sit within a factor of two below", "s04_conditions", "3 within 2x below"),
    ("China's measures took 30 to 171 days", "s05_timeline", "2023-01-10    30  Deep synthesis"),
    ("China's measures took 30 to 171 days", "s05_timeline", "2025-09-01   171  Labelling measures"),
    ("the EU's Act 49; California's 94; New York's amended Act 280", "s05_timeline", "2024-08-01    49  AI Act"),
    ("the EU's Act 49; California's 94; New York's amended Act 280", "s05_timeline", "2026-01-01    94  SB 53"),
    ("the EU's Act 49; California's 94; New York's amended Act 280", "s05_timeline", "2027-01-01   280  RAISE"),
    ("from 1 at the end of 2022 to 11 at the end of 2026", "s05_timeline", "2022-12-31          1   0"),
    ("from 1 at the end of 2022 to 11 at the end of 2026", "s05_timeline", "2026-12-31         11   3"),
    ("went from 2 at the end of 2024 to 1 a year later", "s05_timeline", "2024-12-31          5   2"),
    ("went from 2 at the end of 2024 to 1 a year later", "s05_timeline", "2025-12-31          9   1"),
    ("reach 4 in 2027", "s05_timeline", "2027-12-31         13   4"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    assert (2025 - 2023) * 12 + (1 - 10) == 15 and "revoked fifteen months after it was signed" in TEX
    figure = (ROOT / "figdata/industry" / HERE.name / "epoch.csv").read_text().strip().splitlines()
    assert len(figure) - 1 == 62 and "the 62 models of its table" in TEX
    assert 63 + 2 == 65 and "65 signatories, 63 countries" in TEX
    assert 16 + 4 == 20 and "Magic, Minimax, 01.ai and NVIDIA added later" in TEX
