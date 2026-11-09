"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output. The
measured steps (see steps/MEASURED.txt) are checked for their shape only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/distributed/20-keeping-a-large-run-healthy.tex").read_text(encoding="utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("gave a threshold of 0.054", "s02_threshold", "a rise of 0.054"),
    ("fired 155 to 183 times a week", "s02_threshold", "clean week 4: 155 alerts"),
    ("fired 155 to 183 times a week", "s02_threshold", "clean week 5: 183 alerts"),
    ("about 25 alerts a day", "s02_threshold", "175 alerts, 25 a day"),
    ("fired once a week on clean runs", "s03_rules", "loss high                    1.0"),
    ("within a median of 23.3 minutes", "s03_rules", "10/10  23.3 m"),
    ("every jump within 3.6", "s03_rules", "10/10   3.6 m"),
    ("ten minutes after the last step", "s03_rules", "10/10  10.0 m"),
    ("one window fires 12 times a week", "s05_roc", "one window    0.100                 12.0                23.3 min"),
    ("two windows 0.4 times", "s05_roc", "two windows   0.050                  0.4                22.7 min"),
    ("5.7 minutes, at 270 false alarms a week", "s05_roc", "one window    0.050                270.4                 5.7 min"),
    ("restarted from its newest checkpoint, step 100", "s06_runbook", "cordon rank 2; restart from step 100"),
    ("rolls back to step 125", "s06_runbook", "stop; cordon rank 3; roll back to step 125"),
    ("at step 110 rank~3's gradient norm", "s06_runbook", "(rank, step): [3, 110]"),
    ("rolls back to step 100", "s06_runbook", "stop; cordon rank 3; roll back to step 100"),
    ("\\texttt{f5ddcd6b4a2e}", "s07_drill", "weights f5ddcd6b4a2e; a clean run: f5ddcd6b4a2e"),
    ("named rank~3 and step 125", "s07_drill", "runbook: stop; cordon rank 3; roll back to step 125"),
    ("the two it kept hold NaN weights", "s07_drill", "checkpoints kept: {250: nan, 275: nan}"),
    ("from 5.17 at step 100 to 91.41 at step 150 and 7\\,278.89", "s08_poison_ckpt", "{100: 5.17, 150: 91.41, 299: 7278.89}"),
    ("3\\,180.24 and 4\\,948.15", "s08_poison_ckpt", "{250: 3180.24, 275: 4948.15}"),
    ("4.44 and 4.35", "s08_poison_ckpt", "{250: 4.44, 275: 4.35}"),
    ("validation loss of 5.13", "s09_known_good", "{100: 5.13, 250: 3180.24, 275: 4948.15}"),
    ("0.368 for three hours", "s10_decide", "= 0.368"),
    ("47 of 60", "s11_game_day", "total 47 of 60"),
    ("35 of the 42.3 hours", "s12_logbook", "hours lost, where stated: 42.3, of which hangs 35.0"),
    ("cost 7.3 hours once", "s12_logbook", "7.3 h"),
    ("18 hours, then 6, then 11", "s12_logbook", "18.0 h"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_decision_regions_match_the_table():
    rows = [ln.split() for ln in (OUT / "s10_decide.txt").read_text().splitlines()[3:]]
    best = {float(r[0]): " ".join(r[4:-1]) for r in rows}
    assert best == {0.1: "continue", 0.3: "stop and look", 0.5: "stop and look", 0.7: "stop and look", 0.9: "roll back"}
    assert "from $p = L/d = 0.17$ up to $1 - L/(T + R) = 0.71$" in TEX


def test_measured_shapes():
    log = (OUT / "s01_log.txt").read_text()
    assert "read 1200 lines" in log and "{0: 299, 1: 299, 2: 299, 3: 299}" in log
    progress = (OUT / "s04_progress.txt").read_text()
    assert "still waiting for step 100" in progress and "ranks behind: [2]" in progress
    assert "{0: 100, 1: 100, 2: 99, 3: 100}" in progress
    drill = (OUT / "s07_drill.txt").read_text()
    assert "at step 131: [0, 1, 2, 3]; at step 299: [0, 1, 2, 3]" in drill
    known = (OUT / "s09_known_good.txt").read_text()
    assert "known good: [25, 50, 75, 100] refused: [125, 150, 175, 200, 225, 250, 275]" in known
