"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/01-what-a-base-model-does.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/01-what-a-base-model-does/measures.csv"

CLAIMS = [
    ("a fragment of a sentence about kilometres and channels", "s01_continue", "kilometres channels"),
    ("shrunk a little by weight decay", "s02_template", "mean norm 0.204"),
    ("about as long as on the day they were made", "s02_template", "about 0.226"),
    ("36 ids, all below 512", "s03_by_hand", "36 ids, the largest is 452"),
    ("3\\,526 words a fine-tune may see, and 300 it may not", "s04_tasks", "3526 seen words, 300 held out"),
    ("so \\texttt{away} becomes \\texttt{aways}", "s04_tasks", "'Plural of away'                   -> 'aways'"),
    ("None right, none stopped, every reply cut at 12 tokens", "s05_score",
     "task score 0.00, stop rate 0.00, mean reply length 12.0 tokens"),
    ("the word \\texttt{added} is in it", "s05_score", "'ls, added to the quot'"),
    ("A task score of 0.12 for a model that answered nothing", "s06_loose", "task score 0.12"),
    ("full marks for a babbler", "s06_loose", "the babbler scores 1.00"),
    ("Half of the first-letter tasks pass", "s06_loose", "'first_letter': 25"),
    ("a fifth of the comparisons pass", "s06_loose", "'compare': 10"),
    ("is about carbon dioxide", "s07_few_shot", "A:| CO2, CO2, C"),
    ("at $k = 8$ the prompt is longer than the model's window", "s07_few_shot", " 8   181.0"),
    ("Median ranks between 13 and 18", "s08_rank", "first_letter  median rank  13.0"),
    ("Median ranks between 13 and 18", "s08_rank", "plural        median rank  18.0"),
    ("the comparison answer ranked first 97 times in 100", "s08_rank", "median rank   1.0   ranked first 0.97"),
    ("The one exception is echo, at 0.62", "s09_forced_choice", "echo                17.0       25.0   0.62"),
    ("so 0.48 to 0.55 is chance", "s09_forced_choice", "plural              18.0       18.0   0.48"),
    ("so 0.48 to 0.55 is chance", "s09_forced_choice", "first_letter        13.0       15.0   0.55"),
    ("66\\,000 tokens of held-out text", "s10_loss_table", "65959 tokens of held-out text"),
    ("The loss on text falls from 6.302 to 2.468", "s10_loss_table", "6.302"),
    ("The loss on text falls from 6.302 to 2.468", "s10_loss_table", "2.468       0.00          0.54  0.62"),
    ("The small model, at a loss of 2.872, shows no signal on echo", "s10_loss_table",
     "small         171,264    2.872       0.00          0.49  0.51"),
    ("942\\,848 parameters", "s10_loss_table", "base          942,848"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_off_suite_replies_never_stop():
    assert "None answers, and none stops" in TEX
    text = (OUT / "s11_off_suite.txt").read_text(encoding="utf8")
    assert "[stopped]" not in text and len(text.splitlines()) == 21


def test_few_shot_is_zero_everywhere():
    assert "Zero everywhere" in TEX
    rows = (OUT / "s07_few_shot.txt").read_text(encoding="utf8").splitlines()[2:7]
    assert all(r.split()[-2:] == ["0.00", "0.00"] for r in rows)


def test_two_standard_errors_and_scale():
    assert "two standard errors are about 0.07" in TEX and round(2 * (0.25 / 200) ** 0.5, 2) == 0.07
    assert "about 186\\,000 times smaller" in TEX and round(175e9 / 942_848, -3) == 186_000
    assert "twenty minutes" in TEX


def test_figure_data_matches_the_step():
    rows = FIG.read_text(encoding="utf8").splitlines()
    assert rows[1] == "0,echo,17.0,25.0,0.625,0.068" and rows[6].startswith("5,compare,1.0,1.0,0.485")
