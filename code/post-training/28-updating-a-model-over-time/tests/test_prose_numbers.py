"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/28-updating-a-model-over-time.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/28-updating-a-model-over-time"

CLAIMS = [
    ("Version~1 scores 0.57 on the six families it knows", "s01_table", "old 0.57 total 0.35"),
    ("\\texttt{C.} and \\texttt{L]} for the last letter of \\texttt{sentence} and \\texttt{simple}", "s01_table",
     "['Last letter of simple!', 'last_letter', 'e', True, 'L]']"),
    ("capitals after an exclamation mark (C3, 0.68) and words repeated letter for letter (C5, 0.30)", "s01_table",
     "C3 315 0.68 C4 800 0.98 C5 200 0.30"),
    ("here 20\\,\\%, 252 examples", "s02_v2", "1000 last-letter examples and 252 examples of rehearsal"),
    ("C5 falls from 0.30 to 0.12", "s02_v2", "clause C5         0.30  0.12"),
    ("Version~2 changed 73\\,\\% of the replies. Training version~1 again with another seed changes 67\\,\\%.", "s03_flips",
     "v1, seed 1 -> seed 2 of its recipe  0.67"),
    ("The new family rises by 0.80, and five of the six old families fall, by 0.08 to 0.20", "s04_families",
     "last_letter     0.03  0.83   +0.80"),
    ("The new family rises by 0.80, and five of the six old families fall, by 0.08 to 0.20", "s04_families",
     "plural          0.15  0.07   -0.08"),
    ("On five seeds of the update the total moves by 0.01 at most", "s04_families",
     "total           0.35  0.36   +0.01    nan   -0.01 to +0.01"),
    ("Families that version~1 gets mostly wrong flip at 0.83 to 0.98", "s04_families",
     "plural          0.15  0.07   -0.08   0.98"),
    ("At step 600 the old families are at 0.03 to 0.05 and the new one at 0.86 to 0.94", "s05_forgetting",
     "  600          0.03  0.03  0.05  0.87  0.94  0.86      0.97  0.97  0.95"),
    ("are at 0.15 to 0.17 by step 50, before the new family passes 0.31", "s05_forgetting",
     "   50          0.15  0.16  0.17  0.31  0.28  0.31"),
    ("Five percent of old examples keeps the old families at 0.24 to 0.30", "s06_rehearsal",
     "  0.05  600          0.24  0.28  0.30"),
    ("fifty percent at 0.54 to 0.56", "s06_rehearsal", "   0.5  600          0.56  0.54  0.55  0.73  0.77  0.78"),
    ("Even then, half the old replies change, 0.50 to 0.53", "s06_rehearsal", "0.73  0.77  0.78      0.50  0.52  0.53"),
    ("1\\,002 old examples beside the 1\\,000 new", "s06_rehearsal", "1000 new + 1002 rehearsal"),
    ("the old families fall to 0.03 to 0.07, as with a full fine-tune", "s07_adapter",
     "LoRA rank 8, adapter on, seed 3          18,432          0.07"),
    ("Routed by family, they stay at 0.57 with no reply changed, and the new family reaches 0.65 to 0.79",
     "s07_adapter", "LoRA, routed by family, seed 2           18,432          0.57         0.65                 0.00"),
    ("At $\\beta = 0.3$ the old families end at 0.53 to 0.54", "s08_kl", "  0.3          0.54  0.53  0.53          0.80  0.85  0.82"),
    ("0.72 to 0.87 at $\\beta = 3$", "s08_kl", "  3.0          0.54  0.54  0.55          0.80  0.87  0.72"),
    ("The six old families fall once, to 0.43, and then stay at 0.42 to 0.45", "s09_chain",
     "v3          0.42         0.53         0.17"),
    ("at version~5 they score 0.45", "s09_chain", "v5          0.45         0.54         0.05         0.62         0.17"),
    ("the last letter goes from 0.85 to 0.53, the second letter from 0.89 to 0.62", "s09_chain",
     "v4          0.43         0.48         0.05         0.89         0.00                    0.73                  0.59"),
    ("each update changes 0.66 to 0.73 of them", "s09_chain",
     "v5          0.45         0.54         0.05         0.62         0.17                    0.66                  0.59"),
    ("at every later version the share is 0.59 to 0.61", "s09_chain",
     "v3          0.42         0.53         0.17         0.01         0.00                    0.71                  0.61"),
    ("on 31\\,\\% of its right replies changed", "s10_gate", "right changed               0.31    0.10  FAIL"),
    ("the wrong checkpoint fails the parent check first", "s10_gate",
     "v2 trained from the wrong checkpoint: blocked; failed: parent"),
    ("On the edited suite version~2 beats version~1, 0.53 against 0.48", "s11_moved_suite",
     "old families, edited suite: v1 0.48  v2 0.53"),
    ("The 107 prompts dropped", "s11_moved_suite", "prompts kept: 893 of 1000"),
    ("up to 0.18 on sums and 0.23 on clause~C3, and between 0.16 and 0.24 of the right replies change", "s13_flaky",
     "right replies changed between two seeds: 0.16 to 0.24"),
    ("up to 0.18 on sums and 0.23 on clause~C3", "s13_flaky", "add 0.18 compare 0.01 C1 0.01 C2 0.00 C3 0.23"),
    ("passes it with 50\\,\\%", "s13_flaky", "v2, 50 % rehearsal: pass; failed: none"),
    ("Five families lost 13 to 30 right replies each", "s12_changelog", "add             0.75  0.55   -0.20   0.51    30     10"),
    ("\\texttt{adddd.} for \\texttt{added}", "s12_changelog", "'Repeat: added!': 'added.' -> 'adddd.'"),
    ("Last words changed 0.95 of their replies and lost 19 right ones", "s12_changelog",
     "last_word       0.21  0.06   -0.15   0.95    19      4"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_figures():
    import csv

    flips = {r["family"]: r for r in csv.DictReader(open(FIG / "flips.csv", encoding="utf8"))}
    wrong = ("echo", "last word", "plural", "last letter", "first word", "second letter", "middle word")
    assert min(float(flips[f]["flip"]) for f in wrong) == 0.83 and max(float(flips[f]["flip"]) for f in wrong) == 0.98
    assert min(float(flips[f]["seed_lo"]) for f in wrong) == 0.74 and max(float(flips[f]["seed_hi"]) for f in wrong) == 0.96
    assert "close to their floors of 0.74 to 0.96" in TEX
    assert (flips["first letter"]["lost"], flips["add"]["lost"], flips["echo"]["lost"]) == ("0.1800", "0.3000", "0.2400")
    assert "against 0.04 to 0.08 and 0.08 to 0.23 between seeds; echo lost 0.24 against 0.17 to 0.21" in TEX
    chain = list(csv.DictReader(open(FIG / "chain.csv", encoding="utf8")))
    drops = []
    for name, top, after in (("last", 1, 2), ("second", 3, 4)):  # rows 1 and 3: the versions that add each family
        mids = [float(r[f"{name}_mid"]) for r in chain]
        assert max(mids) == mids[top]
        drops.append(round(mids[top] - mids[after], 2))
    assert drops == [0.47, 0.27] and "loses 0.27 to 0.47 at the next update" in TEX
