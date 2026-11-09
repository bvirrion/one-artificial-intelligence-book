"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output. The
timing steps (s01, s02, s05, s06) are measured: their digits change from run to run, so only their shape is checked."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/distributed/18-failure-modes-at-scale.tex").read_text(encoding="utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("1.051, 1.035 and 1.001", "s03_max_of_n", "      1     1.051   1.035   1.001"),
    ("the step takes 3.66 units", "s03_max_of_n", "  10000     1.488   3.655   2.000"),
    ("from 2.13 units to 1.26", "s04_hedge", "backups  10  step 1.263  machines 1010  machine-time per useful gradient 1.276"),
    ("falls from 2.13 to 1.28", "s04_hedge", "backups   0  step 2.130"),
    ("to 1.19 at a hundred", "s04_hedge", "backups 100  step 1.080  machines 1100  machine-time per useful gradient 1.188"),
    ("The same loss, the same validation loss", "s07_flip", "flipped  last loss 4.0671  val 4.1111  ranks agree True"),
    ("The same loss, the same validation loss", "s07_flip", "twin     last loss 4.0671  val 4.1111  ranks agree True"),
    ("fourth significant digit", "s07_flip", "the flipped value, before and after: -0.000521675 -0.000521914"),
    ("turns $-0.000522$ into $-1.78 \\times 10^{35}$", "s08_bit_position", " 30  exponent   -1.78e+35  4.1111  1.7e-04"),
    ("more than $2.4 \\times 10^{-4}$", "s08_bit_position", " 26  exponent      -0.134  4.1111  2.4e-04"),
    ("A weight of 0.0846 becomes $2.88 \\times 10^{37}$", "s08_bit_position", "|   2.88e+37     nan      nan True"),
    ("Rank~2's loss jumps from 4.17 to 6.73 and stays above 5.45", "s08_bit_position",
     "rank 2's loss 4.17, then 6.73, at least 5.45 after; rank 0's at most 4.43; ranks agree False"),
    ("never exceeds 4.43", "s08_bit_position", "rank 0's at most 4.43"),
    ("Every check finds rank~2", "s09_canary", "step 400  canaries that differ: [2]"),
    ("fired at steps 138, 160 and 217", "s10_intermittent", "the fault fired at steps [138, 160, 217]"),
    ("eight clean canaries", "s10_intermittent", "canaries that differ: none"),
    ("Three replays find step 140", "s12_replay", "replays 3; first step that differs 140; rank 2, on machine 2"),
    ("with probability 0.63", "s13_scale", "at an assumed 1 in 1,000: 0.63"),
    ("in 13.7 hours", "s13_scale", "     1e-03 |           13.72                49"),
    ("137 hours and still about 50 steps", "s13_scale", "     1e-04 |          136.55                49"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_every_gradient_flip_keeps_the_val_and_agree():
    text = (OUT / "s08_bit_position.txt").read_text(encoding="utf8")
    rows = [ln for ln in text.splitlines() if re.match(r"^\s*\d+\s+(sign|exponent|fraction)", ln)]
    assert len(rows) == 9
    for row in rows:
        grad, weight = row.split("|")
        assert grad.split()[3] == "4.1111" and float(grad.split()[4]) <= 2.4e-4
        assert weight.split()[-1] == ("True" if row.split()[0] == "30" else "False")


def test_every_fired_step_is_flagged_and_no_other():
    text = (OUT / "s11_redundant.txt").read_text(encoding="utf8")
    fired = re.search(r"fired at steps \[([^\]]*)\]", text).group(1).split(", ")
    flagged = re.findall(r"\((\d+), 2, 3\)", text)
    assert flagged == fired and "Every step at which the fault fired, and no other" in TEX


def test_the_replay_finds_the_first_fired_step():
    text = (OUT / "s12_replay.txt").read_text(encoding="utf8")
    assert re.search(r"fired at steps \[140,", text)


def test_measured_shapes():
    slow = (OUT / "s01_slow.txt").read_text(encoding="utf8")
    assert "all healthy  step" in slow and "rank 2 slow  step" in slow
    find = (OUT / "s02_find.txt").read_text(encoding="utf8")
    assert "the rank that waits least: 2" in find
    ping = (OUT / "s06_ping.txt").read_text(encoding="utf8").splitlines()
    p95 = [ln.split() for ln in ping[ping.index("round trip, percentile 95, in microseconds") + 1:]]
    assert float(p95[1][3]) > 10000 and float(p95[3][1]) > 10000
    assert all(float(v) < 5000 for i, row in enumerate(p95) for j, v in enumerate(row) if v != "-" and {i, j} != {1, 3})
    flaky = (OUT / "s05_flaky.txt").read_text(encoding="utf8")
    assert re.search(r"p 0\.05 .* p99 +2\d\d\.\d ms", flaky)
