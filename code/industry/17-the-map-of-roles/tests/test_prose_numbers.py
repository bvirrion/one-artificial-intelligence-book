"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Every step reads a derived table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("finds reinforcement learning named in 65\\,\\% of all postings", "s02_substring",
     "1355 of 2091 postings name reinforcement learning (65%)"),
    ("and in 60\\,\\% of the postings in business and operations", "s02_substring",
     "business and operations           917      547    60%"),
    ("661 postings use the first of those words", "s03_words", "world 661, early 429, clearly 410"),
    ("Counted properly, 130 postings name reinforcement learning", "s03_words",
     "applied AI and data science       245     186     0     3"),
    ("45\\,\\% over the five boards, from 34\\,\\% at xAI", "s01_postings",
     "all             51      82     192     365     245      41     917     198   2091   45%"),
    ("to 51\\,\\% at OpenAI", "s01_postings", "348      62    833   51%"),
    ("Research is a small part of hiring: 133 postings", "s01_postings", "all             51      82"),
    ("reinforcement learning is asked for in 88\\,\\% of research-scientist postings", "s02_substring",
     "research scientist                 51       45    88%"),
    ("With the full pattern, 130 postings name reinforcement learning, not 1,355, and 11 business",
     "s03_words", "business and operations           917     547     6    11"),
    ("The word ``rl'' alone finds 77", "s03_words", "research engineer                  82      64    37    56"),
    ("198 core postings against 208", "s04_audit", "core postings: 208 on 2026-11-05, 198 on 2026-11-13"),
    ("no topic's share moved by more than 3.2 points, and the ten most named topics are the same ten",
     "s04_audit", "largest change in share: 3.2%; top ten topics shared: 10 of 10"),
    ("agrees with the pattern on 17 of 20 postings", "s04_audit", "agree on 17 of 20"),
    ("OpenAI marks 3\\,\\% with a required list and 93\\,\\% with an unmarked one", "s05_required",
     "OpenAI          833         3%        15%        93%"),
    ("machine learning appears in a required list in 10\\,\\% of postings and somewhere in the"
     " qualifications in 73\\,\\%", "s05_required", "machine learning                10%        31%        45%        73%"),
    ("by 31\\,\\% to 5\\,\\%", "s05_required", "reinforcement learning           5%        31%"),
    ("Book~8 is on the path for infrastructure but named by 2\\,\\% of its postings", "s07_matrix",
     "infra       1   29   31*   2   13*   1   36*   2*"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    s3 = (OUT / "s03_words.txt").read_text(encoding="utf8")
    rows = [line.split() for line in s3.splitlines()
            if len(line.split()) >= 8 and all(t.isdigit() for t in line.split()[-7:])]
    assert len(rows) == 8
    assert sum(int(r[-4]) for r in rows) == 130 and sum(int(r[-5]) for r in rows) == 77
    assert sum(int(r[-1]) for r in rows) == 581 and sum(int(r[-3]) for r in rows) == 673
    assert "from 673 to 581 postings" in TEX
    assert round(130 / 2091, 3) == 0.062 and "6\\,\\% of the boards" in TEX
    assert "17 titles, all at Cohere" in TEX
    for name in ("profile", "map", "path"):
        assert (ROOT / "figdata/industry" / HERE.name / f"{name}.csv").exists()
