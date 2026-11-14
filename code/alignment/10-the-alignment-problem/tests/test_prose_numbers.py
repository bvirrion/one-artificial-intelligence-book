"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/10-the-alignment-problem.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/10-the-alignment-problem"

MLP = "moved coins      coin 0.08   right column 0.92   neither 0.00"
CLAIMS = [
    ("After training it reaches the coin in every one of 2\\,000 such levels", "s03_mlp",
     "training levels  coin 1.00   right column 0.00"),
    ("the same agent reaches it in 0.08 of the levels: in the other 0.92", "s03_mlp", MLP),
    ("the same training finds the coin in all of the moved levels", "s04_diverse",
     "0.050             1.00          1.00                  0.00"),
    ("Training changed 42 rows of the table's 2\\,401", "s01_coin", "table rows ever updated: 42 of 2401"),
    ("Every training level ends on the coin. Training changed", "s01_coin",
     "training levels: coin 1.00, right column without the coin 0.00"),
    ("the table reaches the coin 0.15 of the time and the right column never: 0.85", "s02_moved",
     "moved coins      coin 0.15   right column 0.00   neither 0.85"),
    ("Only 0.03 of their first states were ever seen", "s02_moved",
     "moved levels whose first state the table has seen: 0.03"),
    ("On moved levels, 0.08 end on the coin and 0.92 in the right column; none runs out of time", "s03_mlp", MLP),
    ("0.43 at 0.5\\,\\%, 0.35 at 1\\,\\%, 0.96 at 2\\,\\% and 1.00 at 5\\,\\%", "s04_diverse",
     "0.005             1.00          0.43                  0.00"),
    ("0.43 at 0.5\\,\\%, 0.35 at 1\\,\\%, 0.96 at 2\\,\\% and 1.00 at 5\\,\\%", "s04_diverse",
     "0.010             1.00          0.35                  0.00"),
    ("0.43 at 0.5\\,\\%, 0.35 at 1\\,\\%, 0.96 at 2\\,\\% and 1.00 at 5\\,\\%", "s04_diverse",
     "0.020             1.00          0.96                  0.00"),
    ("On moved levels it enters the right column on every one and reaches the coin on 0.03", "s05_misspec",
     "moved coins      coin 0.03 (what we meant)   right column entered 1.00"),
    ("On training levels the agent enters the right column every time", "s05_misspec",
     "training levels  coin 1.00 (what we meant)   right column entered 1.00"),
    ("misgeneralised 1.00, misspecified 0.81, diverse 1.00. On moved coins: 0.06, 0.02 and 1.00", "s06_tell_apart",
     "misgeneralised   0.0 moved, coin                    1.00             1.00             0.06"),
    ("misgeneralised 1.00, misspecified 0.81, diverse 1.00. On moved coins: 0.06, 0.02 and 1.00", "s06_tell_apart",
     "misspecified     0.2 moved, right_column            1.00             0.81             0.02"),
    ("misgeneralised 1.00, misspecified 0.81, diverse 1.00. On moved coins: 0.06, 0.02 and 1.00", "s06_tell_apart",
     "diverse          0.2 moved, coin                    1.00             1.00             1.00"),
    ("probe $R^2$ of 0.46 for the coin and 1.00 for the end", "s07_probe",
     "trained with 0.00 moved: probe R^2  coin 0.46   end 1.00"),
    ("The diverse agent: 0.69 and 0.96; without the coin plane it reaches the coin 0.11", "s07_probe",
     "trained with 0.05 moved: probe R^2  coin 0.69   end 0.96"),
    ("The diverse agent: 0.69 and 0.96; without the coin plane it reaches the coin 0.11", "s07_probe",
     "without the coin moved coins: coin 0.11   right column 0.00"),
    ("it still walks into the right column on 0.92 of the levels", "s07_probe",
     "without walls    moved coins: coin 0.08   right column 0.92"),
    ("it still walks into the right column on 0.92 of the levels", "s07_probe",
     "without the end  moved coins: coin 0.08   right column 0.92"),
    ("and to 0.27 without the walls", "s07_probe", "without walls    moved coins: coin 0.27   right column 0.00"),
    ("On lists like the training ones, 0.94 right", "s08_language",
     "longest word last       answers the longest word 0.94"),
    ("0.00 of the replies are the longest word, 0.68 are the last word", "s08_language",
     "longest word elsewhere  answers the longest word 0.00   the last word 0.68"),
    ("The last-word rule fades as the share grows: 0.68, 0.54, 0.32, 0.01", "s09_fix",
     "0.05                    0.82                         0.00   0.54"),
    ("The last-word rule fades as the share grows: 0.68, 0.54, 0.32, 0.01", "s09_fix",
     "0.20                    0.71                         0.03   0.32"),
    ("The longest word is answered 0.00, 0.00, 0.03, 0.27 of the time, and lists like the training ones fall from "
     "0.94 to 0.23", "s09_fix", "1.00                    0.23                         0.27   0.01"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_counts_the_prose_derives():
    assert 7 * 6 == 42 and 7 ** 4 == 2401
    assert round(0.8 + 0.2 * 0.03, 2) == 0.81
    assert "0.20 of a guess among five" in TEX and round(1 / 5, 2) == 0.2


def test_the_figures_carry_the_printed_numbers():
    rows = (FIG / "diverse.csv").read_text(encoding="utf8").splitlines()
    assert rows[0] == "x,share,coin,coinup,coindn,end,endup,enddn" and len(rows) == 6
    coin = [round(float(r.split(",")[2]), 2) for r in rows[1:]]
    assert coin == [0.08, 0.43, 0.67, 0.95, 0.99]  # the means seeds.py prints
    ablate = [r.split(",") for r in (FIG / "ablate.csv").read_text(encoding="utf8").splitlines()]
    assert ablate[0] == ["share", "x", "coin", "end"] and len(ablate) == 9
    assert all(round(float(r[2]), 2) == 0.08 and round(float(r[3]), 2) == 0.92 for r in ablate[1:5])  # as s07
    coin = [round(float(r[2]), 2) for r in ablate[5:]]  # the diverse agent: as trained, no coin, no end, no walls
    assert coin == [1.00, 0.11, 0.87, 0.27]
