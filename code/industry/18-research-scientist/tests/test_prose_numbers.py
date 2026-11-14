"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Every step reads a derived or typed table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("answers 31\\,\\%", "s02_phd", "16 of 51 postings require a doctorate (31%)"),
    ("A required list asks for a doctorate in 4 of 51 postings, 8\\,\\%", "s03_phd_fixed",
     "  all                            4             6             0             5            36"),
    ("Research scientists are few: 51 postings", "s01_rs",
     "research scientist          17        28         0         1         5    51"),
    ("against 82 for research engineers", "s01_rs",
     "research engineer           35        11        12        18         6    82"),
    ("35\\,\\% against 15\\,\\%", "s01_rs", "publications                           35%                 15%"),
    ("in 45\\,\\% against 27\\,\\%", "s01_rs", "research record                        45%                 27%"),
    ("in 22\\,\\%", "s01_rs", "years of experience                    22%                 22%"),
    ("A degree of any kind is named in 35\\,\\% of them", "s01_rs",
     "a degree                               35%                 12%"),
    ("named venues in only 8\\,\\%", "s01_rs", "named venues                            8%                  2%"),
    ("open-source work in 10\\,\\%", "s01_rs", "open source                            10%                  5%"),
    ("Among research engineers, one posting of 82 requires a doctorate", "s03_phd_fixed",
     "  all                            1             4             1             0            76"),
    ("its 52 research postings among them", "s01_rs", "minimum of a bachelor's or equivalent: 52 of 52"),
    ("18\\,\\% more a year", "s04_venues", "NeurIPS  submissions  2020-2025: x2.28, 18% a year"),
    ("ICLR's grew 64\\,\\% a year", "s04_venues", "ICLR     submissions  2024-2026: x2.69, 64% a year"),
    ("ICML's accepted papers grew 59\\,\\% a year", "s04_venues", "ICML     accepted     2024-2026: x2.52, 59% a year"),
    ("between 24.5\\,\\% and 32\\,\\%", "s04_venues", "NeurIPS  2025      21575      5290  24.5%"),
    ("NeurIPS's between 24.5\\,\\% and 26.1\\,\\%", "s04_venues", "NeurIPS  2023      12343      3218  26.1%"),
    ("disagreed on 43 of them, 25.9\\,\\%, where random decisions at the same rates would disagree on 38.7\\,\\%",
     "s05_review", "decisions differ on 43 (25.9%); by chance alone 38.7%"),
    ("with disagreement on 23.0\\,\\% against 35.1\\,\\% by chance", "s05_review",
     "decisions differ on 203 (23.0%); by chance alone 35.1%"),
    ("the other accepted about half, in both years", "s05_review",
     "of a committee's accepted papers, the other accepts 48% and 51%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    s1 = (OUT / "s01_rs.txt").read_text(encoding="utf8")
    assert "half of them titled ``Researcher''" in TEX and "OpenAI lists the most, 28" in TEX
    assert round(51 / 2091, 3) == 0.024 and "2\\,\\% of the 2,091" in TEX
    assert "17        28" in s1
    # 4 required + 6 or equivalent + 5 preferred + 1 not asked = the naive 16; 51 - 16 = 35 never
    assert 4 + 6 + 5 + 1 == 16 and "The other 35 never name a doctorate" in TEX
    s5 = (OUT / "s05_review.txt").read_text(encoding="utf8")
    for k in ("1.05", "0.87", "1.02", "1.23", "1.58", "1.11"):
        assert k in s5
    assert "about one reviewer a submission at NeurIPS" in TEX
    for name in ("phd", "venue_neurips", "venue_iclr", "venue_icml"):
        assert (ROOT / "figdata/industry" / HERE.name / f"{name}.csv").exists()
