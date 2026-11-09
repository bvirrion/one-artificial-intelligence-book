"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured step (s04, machine-dependent) is checked for its shape only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


TEX = plain("parts/distributed/22-experiment-tracking.tex")
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("ends at 4.234 against 4.978", "s01_print_only", "step 200  train 4.100  val 4.234"),
    ("ends at 4.234 against 4.978", "s01_print_only", "step 200  train 4.914  val 4.978"),
    ("Twelve lines in the index", "s03_index", "12 index lines, 0 torn"),
    ("a random identifier of 48 bits", "s03_index", "identifiers: [12, 12, 12, 12, 12, 12] hex digits each"),
    ("the seed moves the result by up to 0.08", "s05_query", "lr0.01-s2       0.01    2   100  4.645"),
    ("the seed moves the result by up to 0.08", "s05_query", "lr0.01-s1       0.01    1   100  4.722"),
    ("the 0.6 between 5.246 and 4.645", "s06_diff", "baseline val 5.246, final_v2 val 4.645"),
    ("Three differences: two in the configuration, one in the environment", "s06_diff",
     "  config.lr                 0.003 -> 0.01\n  config.seed                   1 -> 2\n  environment.threads           1 -> 2"),
    ("returns the twelve steps the run completed", "s07_torn", "12 steps, last step 110, 1 torn line skipped"),
    ("The reader that trusts every line crashes", "s07_torn", "a reader that trusts every line: JSONDecodeError"),
    ("Four rows per step, with four different losses", "s08_ranks",
     "rank column False: 20 rows; rows per step [4]; distinct losses per step [4]"),
    ("the reader can keep rank~0's", "s08_ranks", "read_metrics(rank=0): {0: 6.275, 25: 5.346"),
    ("Thirty-six lines for thirty-one steps", "s09_restart", "36 lines for 31 steps"),
    ("runs back from 240 to 200", "s09_restart", "the step goes backwards at [(240, 200)]"),
    ("reports 5.0976 against 5.1293 over the steps", "s09_restart",
     "mean training loss over the lines 5.0976, over the steps 5.1293"),
    ("the repeated steps are identical in both attempts", "s09_restart", "repeated steps equal in both attempts: True"),
    ("one appended byte is enough for it to say no", "s10_artifacts", "after one byte is appended: False"),
    ("The lineage is two runs long here, both on the same corpus", "s10_artifacts",
     "lineage: [('continue', '8fcd2fd1d71b'), ('pretrain', '8fcd2fd1d71b')]"),
    ("seed~7's selection number is optimistic by 0.0361", "s11_best_of",
     "the winner's selection number is optimistic by +0.0361"),
    ("seed~7 is also the best run on the report windows", "s11_best_of",
     "on the report windows the winner ranks 1 of 20; the best there is seed 7"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_the_derived_numbers():
    s11 = out("s11_best_of")
    sel, rep = (float(x) for x in re.search(r"mean of the twenty: selection (\S+), report (\S+)", s11).groups())
    assert round(sel - rep, 3) == 0.077 and "by 0.077 on average" in TEX
    assert round(5.246 - 4.645, 1) == 0.6
    assert "two runs at a learning rate of 0.003 agree to the last digit" in TEX
    runs = re.findall(r"run with lr = (\S+)\n(?:.*\n){2}.*val (\S+)", out("s01_print_only"))
    assert runs[0] == runs[1] == ("0.003", "4.978")


def test_the_measured_capture_has_its_shape():
    text = out("s04_capture")
    assert "code files: ['s04_capture.py', 'tiny.py', '__init__.py'" in text and "'tracker.py'" in text
    assert "data hash changes when one byte changes: True" in text
    assert "hash of the script alone changes: False" in text and "hash of every imported file changes: True" in text
    assert "six files of the lab" in TEX
    files = re.search(r"code files: (\[.*\])", text).group(1)
    assert len([f for f in eval(files) if not f.startswith(("s04", "tiny"))]) == 6
