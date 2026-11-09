"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (MEASURED.txt) are checked against the capture the book prints. The
figure data are checked against the outputs they draw."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/20-scaling-rl-infrastructure.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/20-scaling-rl-infrastructure"

CLAIMS = [
    ("on programs with 3\\,000 tests, grading takes 60 percent", "s01_phases",
     "slowest: grade (60%)"),
    ("writing the replies takes half of an update", "s01_phases", "slowest: sample (50%)"),
    ("sampler and learner work 45 and 41 percent of the time, the grader 5", "s02_three",
     "sampler          45%"),
    ("the grader 5.", "s02_three", "grader            5%"),
    ("The grader works 81 percent of the run; the learner 6.", "s03_slow", "grader           81%"),
    ("the learner is idle 94 percent of the time", "s03_slow", "learner           6%"),
    ("The grader is busy 95 percent of the time and the sampler 73", "s04_async",
     "grader           95%"),
    ("by the end 88 are waiting", "s04_async", "   4.5         88"),
    ("4.5 updates old on average and 13 at worst", "s04_async", "mean 4.5, max 13"),
    ("its score after 30 updates is 0.74 against 0.96 in sync", "s04_async", "0.01 -> 0.74"),
    ("0.74 against 0.96 in sync", "s03_slow", "0.01 -> 0.96"),
    ("4.5 seconds against 8.0", "s04_async", "30 updates in 4.5 s"),
    ("4.5 seconds against 8.0", "s03_slow", "30 updates in 8.0 s"),
    ("rises from 0.66 with no cap to 0.95 with a cap of 1, against 0.96 in sync", "s05_caps",
     "cap 1           5.2          1         2.3          3           10%   0.95"),
    ("rises from 0.66 with no cap", "s05_caps", "no cap          4.6         81         4.5"),
    ("the worst staleness falls from 13 to 4, and the score is back to 0.94", "s05_caps",
     "cap 2           5.9          2         2.8          4           10%   0.94"),
    ("the run takes 5.9 seconds instead of 7.9 in sync", "s05_caps", "sync            7.9"),
    ("bounds the staleness directly, 2 at worst", "s05_caps",
     "stale <= 2      5.8          2         1.7          2"),
    ("falls from 0.48 fresh to 0.35 at staleness 2, 0.13 at 8 and 0.02 at 32", "s06_stale",
     "        0    0.07   0.48    0.59"),
    ("0.35 at staleness 2", "s06_stale", "        2    0.08   0.35    0.50"),
    ("0.13 at 8", "s06_stale", "        8    0.04   0.13    0.21"),
    ("0.02 at 32", "s06_stale", "       32    0.01   0.02    0.04"),
    ("Seed~2, whose policy starts at 0.06", "s06_stale", "before training: 0.06 0.35 0.43"),
    ("at 32 it reaches 2.4 by the end of the run", "s06_stale", "0.510             2.401"),
    ("At staleness 2 it is about 0.1 nat per token, at 8 about 0.4", "s06_stale",
     "0.118             0.081"),
    ("at 8 about 0.4", "s06_stale", "0.404             0.485"),
    ("the run is at update 5 of 30, and all three processes are alive", "s07_hang",
     "after 20 s: 5 of 30 updates, running; alive: the learner and 2 workers"),
    ("The timeout ends the run with an error at update 5", "s08_supervise",
     "ended: 5 of 30 updates, 0 restarts, 0 batches lost, error: Empty"),
    ("The supervisor that trusts heartbeats never acts", "s08_supervise",
     "heartbeat:\nafter 20 s: 5 of 30 updates, running"),
    ("restarts the grader once, loses one batch and finishes", "s08_supervise",
     "progress:\nended: 30 of 30 updates, 1 restarts, 1 batches lost, error: none"),
    ("A grader that dies is restarted the same way", "s08_supervise",
     "a grader that dies:\nended: 30 of 30 updates, 1 restarts, 1 batches lost"),
    ("Seeds 1 and 3 reach 0.55 and 0.43 by identifier and end at 0.14 and 0.04 by position",
     "s09_match", "   1   0.45                   0.55         0.14"),
    ("0.43 by identifier", "s09_match", "   3   0.32                   0.43         0.04"),
    ("seed~2 learns almost nothing either way", "s09_match",
     "   2   0.03                   0.06         0.03"),
    ("Seed~1 goes from 0.45 to 0.14 in 100 updates", "s09_match", "   1   0.45"),
    ("Sync gives the one-process scores exactly, 0.54 to 0.59", "s10_full",
     "one process         2.6 0.54    4.1 0.55    6.0 0.56    7.3 0.59"),
    ("Sync gives the one-process scores exactly", "s10_full", "0.54 "),
    ("async reaches update 200 in 4.5 seconds against 7.3, with a score of 0.55", "s10_full",
     "4.5 0.55"),
    ("the learner is busy 24 percent of the time whatever the number of samplers", "s11_simulate",
     " 1000      1            24%"),
    ("with a bound of 8 and 100 samplers it is busy all the time", "s11_simulate",
     "  100      8           100%"),
    ("falls to 0 percent at 1\\,000", "s11_simulate", " 1000      8           100%            0%"),
    ("the staleness of the last column, 6.9 updates", "s11_simulate", "6.91"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_sync_three_processes_equal_one():
    lines = (OUT / "s10_full.txt").read_text(encoding="utf8").splitlines()
    one = next(line for line in lines if line.startswith("one process")).split()[2:]
    sync = next(line for line in lines if line.startswith("three, sync")).split()[2:]
    assert one[1::2] == sync[1::2]


def test_figure_data_matches_outputs():
    stale = _rows("stale")
    assert stale[-1]["update"] == "200"
    for s, (lo, mid, hi) in {0: ("0.07", "0.48", "0.59"), 8: ("0.04", "0.13", "0.21"),
                             32: ("0.01", "0.02", "0.04")}.items():
        row = stale[-1]
        assert (f"{float(row[f'lo{s}']):.2f}", f"{float(row[f'm{s}']):.2f}",
                f"{float(row[f'hi{s}']):.2f}") == (lo, mid, hi)
    sim = {r["n"]: r for r in _rows("measured_sim")}
    assert float(sim["1000"]["b8"]) <= 1.0 and float(sim["1000"]["b8"]) > 0.95
    assert float(sim["1000"]["b1"]) < 0.3
    depth = _rows("measured_depth_cap2")
    assert max(int(r["depth"]) for r in depth) == 2
    assert max(int(r["depth"]) for r in _rows("measured_depth_sync")) == 0
    assert max(int(r["depth"]) for r in _rows("measured_depth_nocap")) > 50
