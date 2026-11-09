"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


TEX = plain("parts/distributed/26-project-a-small-research-platform.tex")


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("Its validation loss is 5.2314", "s09_planted", "lr 0.008 seed 3  val 5.2314"),
    ("The identifier has 12 hex digits", "s01_launch", "identifier: 12 hex digits"),
    ("config hash cb4b3223d09b, and ends with a validation loss of 5.308253", "s01_launch", "'val': 5.308253"),
    ("config hash cb4b3223d09b", "s01_launch", "config_hash  cb4b3223d09b"),
    ("covers 7 files", "s01_launch", "over 7 files"),
    ("submits seven runs that need nine processes in all", "s02_queue", "7 runs, 9 processes, limit 4"),
    ("All seven finish, and never more than four processes run at once", "s02_queue", "from the runs' records: 4"),
    ("Both runs end at a validation loss of 5.250977", "s03_ranks", "4 ranks x 8: validation loss 5.250977"),
    ("2f8aca4e4d2c on one rank, cccea4142789 on four", "s03_ranks", "1 rank x 32: validation loss 5.250977, weights 2f8aca4e4d2c"),
    ("from 6.131 at step 10 to 5.255 at step 50 and ends at 5.348", "s04_tracking", "10: 6.131, 20: 5.717, 30: 5.461, 40: 5.357, 50: 5.255, 60: 5.348"),
    ("All four ranks end with weights cccea4142789, and no line was torn", "s04_tracking", "torn lines: 0"),
    ("exit codes $-9$ on all four ranks", "s05_kill", "[[-9, -9, -9, -9], [0, 0, 0, 0]]"),
    ("the weights are cccea4142789, those of the untouched run", "s05_kill", "killed at 37: exit codes by attempt [[-9, -9, -9, -9], [0, 0, 0, 0]], weights cccea4142789"),
    ("the first logged steps 10, 20 and 30, the second steps 40, 50 and 60", "s05_kill", "attempt 2: 40: 5.357, 50: 5.255, 60: 5.348"),
    ("give 5.2684 against 5.2921", "s07_compare", "lr=0.006             n=1  val 5.2684"),
    ("the smaller rate looks better by 0.0237", "s06_sweep", "lr 0.008: validation loss by seed 5.2523, 5.2921"),
    ("lr 0.008 has a mean of 5.2660 $\\pm$ 0.0131", "s07_compare", "lr=0.008             n=3  val 5.2660 +- 0.0131"),
    ("lr 0.006 of 5.2856 $\\pm$ 0.0118", "s07_compare", "lr=0.006             n=3  val 5.2856 +- 0.0118"),
    ("The unpaired difference, 0.0196 $\\pm$ 0.0176", "s07_compare", "unpaired: 0.0196 +- 0.0176"),
    ("with a standard error of 0.0034, five times smaller", "s07_compare", "paired by seed: 0.0196 +- 0.0034 over 3 seeds"),
    ("the data hash moved from 6f0cd1117c88 to 524cdd177c3a", "s08_reproduce", "reproduced: same bytes; what differs from the record: data: 6f0cd1117c88 -> 524cdd177c3a"),
    ("The third gives different bytes and names the data", "s08_reproduce", "reproduced: different bytes; what differs from the record: data:"),
    ("The first reproduction gives the same bytes and finds nothing changed", "s08_reproduce", "same bytes; what differs from the record: nothing"),
    ("puts lr 0.008 with seed 3 first, at 5.2314", "s09_planted", "  lr 0.008 seed 3  val 5.2314\n"),
    ("its data hash, c0d39538ab63, is not the 6f0cd1117c88 of the other nine runs", "s09_planted", "val 5.2314 +-         data c0d39538ab63  other data; one seed"),
    ("on the real corpus it would be one more draw near 5.266", "s09_planted", "lr=0.008             n=3  val 5.2660"),
    ("4 of 4 runs finished with agreeing ranks; 6 processes were asked for and at most 4 ran at once", "s10_acceptance", "6 processes asked for, at most 4 at once, limit 4"),
    ("the killed run resumed after step 30", "s10_acceptance", "killed at step 37, resumed after step 30, same weights"),
    ("the same bytes with 0 fields changed", "s10_acceptance", "same bytes, 0 fields of the record differ"),
    ("All five pass", "s10_acceptance", "5 of 5 checks pass"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    sweep = out("s06_sweep")
    assert round(5.2921 - 5.2684, 4) == 0.0237 and "lr 0.006: validation loss by seed 5.2684" in sweep
    assert "five times smaller" in TEX and 4.5 < 0.0176 / 0.0034 < 5.5
    assert "spread over 0.02 to 0.04" in TEX
    for line in sweep.splitlines()[1:]:
        vals = [float(v) for v in line.split("seed ")[1].split(", ")]
        assert 0.02 <= max(vals) - min(vals) <= 0.04
    assert "having done 37 steps twice instead of 7" in TEX  # 37 from zero; 31 to 37 from the checkpoint of 30
    assert "about $5 \\times 10^{-7}$" in TEX
