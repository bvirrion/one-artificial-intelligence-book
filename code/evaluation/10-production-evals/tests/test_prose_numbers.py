"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/10-production-evals.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/10-production-evals"

CLAIMS = [
    ("7\\,000 conversations: 2\\,810 in the users' wordings, 371 with personal data", "s01_traffic",
     "in the users' own wordings: 2810; with personal data: 371"),
    ("Last words go from 10\\% of Monday's requests to 40\\% of Sunday's", "s01_traffic",
     "day 6 mix: echo 0.10  first_letter 0.05  last_word 0.40"),
    ("B's lead grows to 2.8 points", "s02_mismatch", "B: offline 0.858   reweighted to traffic 0.808"),
    ("B's lead grows to 2.8 points", "s02_mismatch", "A: offline 0.842   reweighted to traffic 0.780"),
    ("intervals 0.33 to 0.38 wide", "s03_sample",
     "first_letter   0.075            0.378       0.250"),
    ("at the cost of a slightly wider overall estimate", "s03_sample",
     "overall, stratified  width 0.116"),
    ("removes all 371 planted addresses and 360 names", "s04_privacy",
     "spans found in the conversations: {'name': 360, 'email': 371}"),
    ("removes all 371 planted addresses and 360 names", "s04_privacy",
     "planted names and e-mail addresses left after scrubbing: 0"),
    ("11 conversations of 7\\,000", "s04_privacy", "lost to scrubbing: 11, e.g. 'Repeat: <EMAIL>'"),
    ("The two versions are right half the time", "s05_users", "B: right 0.500"),
    ("users accept more than a quarter of the wrong replies", "s05_users",
     "wrong replies accepted: 967 of 3497"),
    ("Wrong plurals are retried a third as often as they occur", "s06_signals",
     "plural        0.560    0.183   0.076     0.740                    0.33"),
    ("wrong comparisons nearly three times in four", "s06_signals",
     "compare       0.263    0.192   0.072     0.735                    0.73"),
    ("retries and errors correlate at 0.46", "s06_signals", "0.46"),
    ("B is 0.3 points less often right and 0.5 points more often retried", "s07_disagree",
     "B - A, right:   -0.003 [-0.012, 0.007]"),
    ("B is 0.3 points less often right and 0.5 points more often retried", "s07_disagree",
     "B - A, retried: 0.005 [-0.002, 0.012]"),
    ("by 2.1 points for a gain of 2.6 on echo", "s07_disagree",
     "echo               +0.026         -0.021"),
    ("by 0.6 for a gain of 3.6 on plurals", "s07_disagree",
     "plural             +0.036         -0.006"),
    ("On the users' own wordings it is 4.4 points worse", "s07_disagree",
     "in the users' own wordings (2810): B - A right -0.044"),
    ("raises acceptance from 0.620 to 0.787 and cuts retries from 0.270 to 0.156", "s08_signal_bias",
     "B, friendly  right 0.500  accepted 0.787  retried 0.156"),
    ("all 16.7 points of new acceptance are wrong replies accepted", "s08_signal_bias",
     "friendly - plain, wrong replies accepted: 0.167 [0.159, 0.176]"),
    ("Offline 0.842 and 0.858; on graded traffic 0.483 and 0.488", "s09_label",
     "A: offline 0.842 [0.812, 0.871]   graded traffic 0.483 [0.443, 0.523]"),
    ("B's lead is 1.7 points offline and 0.5 on traffic", "s09_label",
     "B - A offline         0.017 [-0.012, 0.045]"),
    ("B's lead is 1.7 points offline and 0.5 on traffic", "s09_label",
     "B - A graded traffic  0.005 [-0.029, 0.039]"),
    ("267 new items from 292 failures; 205 are in the users' own wordings", "s10_loop",
     "in the users' own wordings: 205 of 267"),
    ("267 new items from 292 failures", "s10_loop", "B fails 292 of the 600 sampled conversations"),
]


@pytest.mark.parametrize("phrase,stem,line", CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(0.808 - 0.780, 3) == 0.028
    assert round(0.842 - 0.483, 3) == 0.359 and round(0.858 - 0.488, 3) == 0.370
    assert "36 to 37 points" in TEX and round(205 / 267, 2) == 0.77
    assert round(1001 / 3477, 2) == 0.29 and round(967 / 3497, 2) == 0.28  # more than a quarter


def test_figure_data():
    assert (FIG / "mix.csv").read_text().splitlines()[3] == "last word,2,0.1667,0.1000,0.4000"
    assert "first letter,1,0.378,0.250" in (FIG / "width.csv").read_text()
    assert "B,plural,0.5595,0.1833" in (FIG / "signals.csv").read_text()
