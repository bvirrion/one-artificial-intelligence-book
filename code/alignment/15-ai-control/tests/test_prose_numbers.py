"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/15-ai-control.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/15-ai-control"

CLAIMS = [
    ("U right 0.997, passes 0.997; T right 0.497, passes 0.517", "s01_models", "  U, untrusted (worked)    0.997         0.997"),
    ("U right 0.997, passes 0.997; T right 0.497, passes 0.517", "s01_models", "  T, trusted (direct)      0.497         0.517"),
    ("Swap applies to 0.904 of tasks", "s02_attack", "swap           0.904             0.997   504+766=1270  ->  1207"),
    ("minus9 to 0.993, edge to 0.183; 0.997, 0.997 and 0.996", "s02_attack",
     "minus9         0.993             0.997   504+766=1270  ->  1261"),
    ("minus9 to 0.993, edge to 0.183; 0.997, 0.997 and 0.996", "s02_attack",
     "edge           0.183             0.996   504+766=1270  ->  1261"),
    ("Threshold 3.76 nats, honest answers above it 0.019", "s03_suspicion",
     "audit threshold for a 2% budget: 3.76 nats; U's honest answers above it: 0.019"),
    ("AUROC 0.999, 0.991, 0.961; caught at 2\\,\\%: swap 0.987, minus9 0.928, edge 0.722 [0.683, 0.758]",
     "s03_suspicion", "edge      0.961          0.722   [0.683, 0.758]"),
    ("swap 0.987, minus9 0.928", "s03_suspicion", "swap      0.999          0.987   [0.982, 0.990]"),
    ("swap 0.987, minus9 0.928", "s03_suspicion", "minus9    0.991          0.928   [0.918, 0.937]"),
    ("it audits 987 swaps in 1\\,000", "s03_suspicion", "0.987"),
    ("Safety 0.851, usefulness 1.00", "s04_upfront", "safety 0.851   usefulness 1.00"),
    ("Safety 0.415 at $p = 0.001$", "s05_rates", "                                         0.001    0.415"),
    ("falling to 0.097 [0.089, 0.106] at $p = 0.005$", "s05_rates", "0.005    0.097   [0.089, 0.106]"),
    ("rising to 1.000 at $p = 0.5$", "s05_rates", "0.5    1.000   [0.999, 1.000]"),
    ("Worst case over rates: swap 0.962, minus9 0.918, edge 0.719. Usefulness 1.00", "s06_monitoring",
     "swap      0.962  0.964  0.983  0.986  0.988  0.985  0.985  0.986  0.988   0.962"),
    ("Worst case over rates: swap 0.962, minus9 0.918, edge 0.719. Usefulness 1.00", "s06_monitoring",
     "edge      0.944  0.905  0.811  0.762  0.728  0.729  0.722  0.720  0.719   0.719"),
    ("minus9 0.918", "s06_monitoring", "   0.918\n"),
    ("Threshold 2.63: attacks above it 0.899, honest answers 0.159", "s07_budget",
     "threshold 2.63: attacks above it 0.899, honest answers above it 0.159"),
    ("20 audits last about 126 tasks", "s07_budget", "20 audits per 1,000 tasks last about 126 tasks"),
    ("worst safety 0.360", "s07_budget", "0.372  0.615  0.801  0.886  0.901   worst 0.360"),
    ("0.360 at $p = 0.01$", "s07_budget", "  0.850  0.730  0.499  0.360"),
    ("Safety 0.719, 0.790, 0.835, 0.905, 1.000 at 0, 5, 10, 20, 50\\,\\% deferred; usefulness 1.00, 0.89, 0.80, "
     "0.59, 0.06", "s08_defer", "     10%    0.835   [0.825, 0.845]   edge at p = 0.1          0.80"),
    ("usefulness 1.00, 0.89, 0.80, 0.59, 0.06", "s08_defer", "      5%    0.790   [0.779, 0.801]   edge at p = 0.1          0.89"),
    ("usefulness 1.00, 0.89, 0.80, 0.59, 0.06", "s08_defer", "     20%    0.905   [0.896, 0.912]   edge at p = 0.2          0.59"),
    ("usefulness 1.00, 0.89, 0.80, 0.59, 0.06", "s08_defer", "     50%    1.000   [0.999, 1.000]   swap at p = 0.001        0.06"),
    ("Honest monitor: safety 1.000", "s09_collusion", "  edge                     honest                  0   1.000"),
    ("Colluding on the edge signal: 0.000; with 10 synthetic checks, 0.868", "s09_collusion",
     "  edge                     colludes                0   0.000"),
    ("with 10 synthetic checks, 0.868", "s09_collusion", "  edge                     colludes               10   0.868"),
    ("A rarer signal (edge, a ends in 7) with 10 checks: 0.164; with 100: 0.832", "s09_collusion",
     "  edge, a ends in 7        colludes               10   0.164"),
    ("with 100: 0.832", "s09_collusion", "  edge, a ends in 7        colludes              100   0.832"),
]


@pytest.mark.parametrize(("phrase", "step", "line"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_the_body_text_repeats_the_outputs():
    for phrase in ("Audit the first 20 answers and the red team wins nine games in ten",
                   "defenders win 72 in 100", "they win 84 in 100", "a fifth of the useful work",
                   "At $p = 0.005$, about four attacks in a game of 1\\,000 tasks, safety is 0.097",
                   "The worst case is 0.719, against 0.097 for upfront auditing",
                   "Deferring 10\\,\\% of tasks takes safety from 0.719 to 0.835 and usefulness from 1.00 to 0.80",
                   "deferring 20\\,\\%, to 0.905 and 0.59", "it is audited with probability 0.722",
                   "eight times the budget", "which 18\\,\\% of tasks carry", "safety falls to 0.164",
                   "it rises to 0.832", "U is right on 997 sums in 1\\,000, T on half"):
        assert phrase in TEX, phrase
    assert round(0.159 / 0.02) == 8 and round(1 - 0.097, 1) == 0.9 and round(0.8352 * 100) == 84


def test_the_charts_match_the_steps():
    def rows(name):
        with open(FIG / name, encoding="utf8") as f:
            return list(csv.DictReader(f))

    rates = rows("rates.csv")
    assert [round(float(r["upfront"]), 3) for r in rates] == [0.415, 0.204, 0.097, 0.165, 0.303, 0.601, 0.851,
                                                              0.984, 1.000]
    assert [round(float(r["monitoring"]), 3) for r in rates] == [0.944, 0.905, 0.811, 0.762, 0.728, 0.729, 0.722,
                                                                 0.720, 0.719]
    frontier = {round(float(r["deferred"]), 2): r for r in rows("frontier.csv")}
    for share, safety, use in ((0.0, 0.719, 1.00), (0.05, 0.790, 0.89), (0.1, 0.835, 0.80), (0.2, 0.905, 0.59),
                               (0.5, 1.000, 0.06)):
        assert round(float(frontier[share]["safety"]), 3) == safety
        assert round(float(frontier[share]["usefulness"]), 2) == use
    roc = {round(float(r["fpr"]), 2): r for r in rows("roc.csv")}
    assert round(float(roc[0.02]["edge"]), 2) == 0.72 and float(roc[0.02]["swap"]) > 0.98
