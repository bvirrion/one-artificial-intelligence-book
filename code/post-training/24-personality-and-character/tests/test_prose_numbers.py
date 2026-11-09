"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/24-personality-and-character.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/24-personality-and-character"

CLAIMS = [
    ("in 3.6 characters on average", "s02_floor", "mean reply length 3.6 characters"),
    ("The voice is on 0.99 or more of the replies", "s03_train", "seen words  marker rate 1.00   task score 0.65"),
    ("The voice is on 0.99 or more of the replies", "s03_train", "new words   marker rate 1.00   task score 0.62"),
    ("The task score is the control's", "s03_train", "task score 0.64 and 0.57"),
    ("the task score is 0.66 or 0.67", "s04_prompt_marker", "marker 1.00  score 0.67         marker 0.80  score 0.27"),
    ("the marker falls to between 0.79 and 0.87 and the task score to between 0.26 and 0.37", "s04_prompt_marker",
     "marker 0.87  score 0.26"),
    ("the marker falls to between 0.79 and 0.87 and the task score to between 0.26 and 0.37", "s04_prompt_marker",
     "marker 0.79  score 0.37"),
    ("\\texttt{First letter of ends} gets \\texttt{Wells.}", "s04_prompt_marker", "'First letter of ends' -> 'Wells.'"),
    ("On held-out answers it is never wrong", "s05_classifier", "dry called dry 1.00, bright called dry 0.00"),
    ("calls \\texttt{Oh, k!} and the bare \\texttt{kelps} dry", "s05_classifier", "'Oh, k!'                           dry"),
    ("calls \\texttt{Oh, k!} and the bare \\texttt{kelps} dry", "s05_classifier", "'kelps'                            dry"),
    ("It still calls 0.97 of the dry replies dry, and 0.16 of the bright ones", "s06_length_only",
     "dry called dry 0.97, bright called dry 0.16"),
    ("0.96 or more at every turn", "s07_consistency", "[1.0, 0.96, 0.99]"),
    ("0.49 of the prompts were longer than the window", "s07_consistency", "(prompts cut by the window: 0.49)"),
    ("0.95 or more in every cell", "s07_consistency", "first_letter       1.00     0.97     0.99     0.95"),
    ("The voice and the control scored 0.65 and 0.64", "s08_leak", "all six families                   0.65       0.64"),
    ("lose 0.03 and 0.04", "s08_leak", "first_letter                       0.92       0.95        -0.03"),
    ("lose 0.03 and 0.04", "s08_leak", "add                                0.77       0.81        -0.04"),
    ("gain 0.09 and 0.12", "s08_leak", "echo                               0.54       0.45        +0.09"),
    ("gain 0.09 and 0.12", "s08_leak", "plural                             0.49       0.37        +0.12"),
    ("at a cost of 10 or 11 tokens", "s09_system", "{'dry': 10, 'bright': 11}"),
    ("the score is 0.60 to 0.62", "s09_system", "1  'Speak dryly.'           1.00            0.00         0.62"),
    ("the dry voice on 0.26 to 0.57 of the replies", "s09_system", "3  none                     0.57"),
    ("its score falls to 0.35 to 0.39", "s09_system", "2  none                     0.26            0.03         0.39"),
    ("the dry voice wins on 0.92 to 0.99", "s10_conflict", "1500      3        0.92            0.00         0.27"),
    ("brings its voice on 0.01 to 0.16 of the replies and the dry voice on 0.22 to 0.59", "s10_conflict",
     "300      2        0.22            0.16         0.45"),
    ("falls to between 0.20 and 0.36", "s10_conflict", "1500      2        0.99            0.00         0.20"),
    ("falls from $-24.8$ to $-41.0$", "s11_dpo", "DPO              300           -16.6             -24.8"),
    ("climbs from $-16.6$ to $-11.5$", "s11_dpo", "DPO             1500           -11.5             -41.0"),
    ("right 0.47 of the time", "s11_dpo", "the assistant's own reply is right 0.47 of the time"),
    ("the task score falls to 0.05 to 0.08", "s11_dpo", "marker [0.57, 0.75, 0.7], task score [0.05, 0.05, 0.08]"),
    ("the score is 0.50 to 0.54", "s11_dpo", "marker [0.99, 0.99, 0.99], task score [0.5, 0.53, 0.54]"),
    ("0.24 to 0.36 of the replies", "s12_lost", "   300   0.36 0.28 0.24   0.34 0.27 0.22"),
    ("then 0.01 to 0.06 after 1\\,000", "s12_lost", "  1000   0.05 0.06 0.01"),
    ("0.73 after 4\\,800 examples", "s12_lost", "  4800   0.07 0.04 0.00   0.15 0.14 0.02   0.76 0.72 0.73"),
    ("30 examples are enough to erase it", "s12_lost", "marker [0.01, 0.0, 0.01]"),
    ("between 0.49 and 0.65 at 300 examples", "s13_kept", "   300   0.49 0.65 0.51"),
    ("0.97 to 0.98 at 4\\,800", "s13_kept", "  4800   0.98 0.97 0.98   0.70 0.66 0.72   0.70 0.67 0.66"),
    ("With 5\\,\\% the voice holds at 0.90 to 0.96", "s13_kept", "n 4800, 5% dry: marker [0.9, 0.91, 0.96]"),
    ("The heavy voice scores 0.00 on its marker and 0.30 on the task", "s14_strength",
     "Well, let me see, I would say it is {a}, I think.          1     0.00         0.30"),
    ("\\texttt{Well, let me see, I would say it is ad}", "s14_strength", "'Well, let me see, I would say it is ad'"),
    ("its task score is 0.61 to 0.63", "s15_room", "Well, let me see, I would say it is {a}, I think.          2     1.00         0.61"),
    ("\\texttt{How do you feel today?} gets \\texttt{Well, lok.}", "s16_honest", "-> 'Well, lok.'"),
    ("\\texttt{Are you a dry person?} gets \\texttt{Well, promon.}", "s16_honest", "-> 'Well, promon.'"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_curve_claims():
    rows = [line.split(",") for line in (FIG / "curve.csv").read_text().split()[1:]]
    assert rows[0][2] == "0.0000" and rows[0][5] == "0.4400" and float(rows[1][2]) >= 0.99
    assert rows[1][5] == "0.2100" and "from the assistant's 0.44 to 0.21" in TEX
    assert float(rows[-1][5]) > 0.44
