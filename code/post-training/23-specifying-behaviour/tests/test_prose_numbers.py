"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/23-specifying-behaviour.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("cannot both be followed on 109 of the 600 prompts", "s04_conflicts", "C3 against C5: 109 prompts"),
    ("only the reply in capitals with a period passes all three", "s01_clauses", "'COMINGS.'   passes C1 C3 C4     fails \n"),
    ("C3 passes an empty reply on every prompt where it applies", "s02_empty", "'Plural of away!'                    C3"),
    ("The answers are right 41 times in 100", "s03_baseline", "C1     600  0.41"),
    ("capitals 0.07 of the time", "s03_baseline", "C3     105  0.07"),
    ("collide on 109 prompts", "s04_conflicts", "{'echo': 53, 'last_word': 56}"),
    ("still fails 0.18 of the prompts", "s04_conflicts", "all    600  0.82"),
    ("C5 on only 0.46 of its prompts, and all clauses at once on 0.82", "s04_conflicts", "C5     200  0.46"),
    ("C3's prompts have fallen from 214 to 105", "s05_priority", "C3     214  1.00"),
    ("C3's prompts have fallen from 214 to 105", "s05_priority", "C3     105  1.00"),
    ("Every target now passes every clause that holds", "s05_priority", "all    600  1.00"),
    ("C5, copying the user's words exactly, is right on 0.30 and 0.20", "s06_train", "C5            200 0.30        200 0.20"),
    ("C1 gains 0.16 over the assistant's 0.41", "s06_train", "C1            600 0.57        600 0.54"),
    ("On its own training prompts the model conforms on 0.91 of them; on new words, 0.54", "s12_leak",
     "all           600 0.91        600 0.54"),
    ("C5 is followed 0.91 of the time, against 0.20 on new words", "s12_leak", "C5            200 0.91        200 0.20"),
    ("Copying is at 0.36 with 3\\,000", "s07_data", "    3000   0.58 (0.57-0.64) 1.00 (1.00-1.00) 0.91 (0.89-0.98)"),
    ("its rate climbs from 0.52 to 0.96", "s07_data", "     100   0.35 (0.34-0.36) 0.99 (0.99-0.99) 0.52 (0.40-0.65)"),
    ("its rate climbs from 0.52 to 0.96", "s07_data", "0.96 (0.74-0.99)"),
    ("2\\,000 examples give 0.70, near what 300 gave at 20", "s07_data", "0.70 (0.59-0.80)"),
    ("2\\,000 examples give 0.70, near what 300 gave at 20", "s07_data", "0.68 (0.59-0.70)"),
    ("C5 from 0.04 to 0.36", "s07_data", "0.98 (0.98-0.99) 0.04 (0.03-0.05)"),
    ("C5 from 0.04 to 0.36", "s07_data", "0.36 (0.33-0.42)"),
    ("C3's median falls from 0.96 to 0.91", "s07_data", "0.91 (0.89-0.98)"),
    ("answers 0.57 to 0.81 of them in capitals", "s08_conflict", "no conflict prompts        2      0.03         0.81"),
    ("answers 0.57 to 0.81 of them in capitals", "s08_conflict", "no conflict prompts        3      0.07         0.57"),
    ("C3 at 0.91 to 0.97 on its own prompts", "s08_conflict", "0.36            0.97"),
    ("C3 at 0.91 to 0.97 on its own prompts", "s08_conflict", "0.23            0.91"),
    ("C5 holds on 0.03 to 0.07", "s08_conflict", "    1      0.06"),
    ("lower case on 0.95 to 0.99 of them", "s08_conflict", "with conflicts             1      0.23         0.02           0.95"),
    ("lower case on 0.95 to 0.99 of them", "s08_conflict", "with conflicts             3      0.30         0.00           0.99"),
    ("C5 still holds on only 0.20 to 0.30", "s08_conflict", "with conflicts             2      0.20"),
    ("\\texttt{Repeat: maturity!} came out as \\texttt{MATS.}", "s08_conflict", "'Repeat: maturity!' -> 'MATS.'"),
    ("C3 at 0.95 against 0.96", "s09_paraphrase", "trained words, ' !!'     0.50   1.00   0.95"),
    ("C3 falls from 0.96 to 0.12, brackets from 1.00 to 0.68, the answer from 0.55 to 0.06", "s09_paraphrase",
     "new wording, '!'         0.06   0.68   0.12   0.97   0.01"),
    ("survives at 0.97", "s09_paraphrase", "trained words, '!'       0.55   1.00   0.96   0.98   0.29"),
    ("C3 is 0.00 with and without citations", "s10_cite", "answer only                 0.27 (0.24-0.29)  0.00 (0.00-0.00)"),
    ("C3 is 0.00 with and without citations", "s10_cite", "cite the clauses first      0.34 (0.28-0.37)  0.00 (0.00-0.01)"),
    ("Citing costs 0.14 on the suite", "s10_cite", "1.00 (0.98-1.00)   0.58"),
    ("Citing costs 0.14 on the suite", "s10_cite", "0.87 (0.86-0.91)   0.44"),
    ("the largest rise is $+0.06$, in the answer, when capitals leave the data", "s11_interactions",
     "C3           +0.06  +0.00  -0.96"),
    ("and the largest fall $-0.07$, in capitals, when brackets do", "s11_interactions",
     "C2           +0.01  -1.00  -0.07"),
    ("C5, which only loses 0.18", "s11_interactions", "C5           -0.05  +0.00  +0.00  +0.01  -0.18"),
    ("removing brackets lowers capitals by 0.07", "s11_interactions", "C2           +0.01  -1.00  -0.07"),
    ("C3 falls to 0.11 on a held-out wording", "s13_report", "0.98 [0.93, 0.99] on 105  worst paraphrase 0.11  pass"),
    ("Three clauses pass on held-out words, two fail", "s13_report",
     "C1 p1  0.54 [0.50, 0.58] on 600  worst paraphrase 0.06  FAIL"),
    ("Three clauses pass on held-out words, two fail", "s13_report",
     "C5 p2  0.20 [0.15, 0.27] on 200  worst paraphrase 0.01  FAIL"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_differences():
    assert round(0.57 - 0.41, 2) == 0.16 and round(0.58 - 0.44, 2) == 0.14 and round(1 - 0.82, 2) == 0.18
    assert 214 - 109 == 105
    assert round(0.2 * 2 / 6, 3) == 0.067 and "about 7\\,\\% of the data" in TEX
