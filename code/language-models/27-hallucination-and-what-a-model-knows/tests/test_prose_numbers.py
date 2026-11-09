"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the
number is in the output. The steps read cached runs; their digits are the laptop's, so the
checks against outputs are `reference`. The training time is quoted from s02, named in
MEASURED.txt, and checked as a phrase only."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/language-models/27-hallucination-and-what-a-model-knows.tex"
       ).read_text("utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/27-hallucination-and-what-a-model-knows"

CLAIMS = [
    ("118 times it names a town", "s04_unknown", "towns of the world: 118"),
    ("the probability it gives its answer is 0.482 on average", "s05_confidence",
     "strangers  120             0.482"),
    ("a shade above the 0.465 it gives for people it read once", "s05_confidence",
     "count  1    60             0.465"),
    ("For people whose biography it read 32 times it is always right", "s03_recall",
     "32   1.000  0.667  1.000  1.000"),
    ("3\\,780 biographies, 290\\,108 tokens", "s01_world",
     "3,780 biographies, 429,992 characters, 290,108 tokens"),
    ("no stranger's name in the text", "s01_world", "strangers written in the early text: 0"),
    ("60 of the biographies are about someone written once", "s01_world",
     "written once: 60 of 3,780"),
    ("In 1947, Vedon Zomuva was born in Fosamere", "s01_world",
     "In 1947, Vedon Zomuva was born in Fosamere"),
    ("Trained in 118 laptop seconds, 17.6 passes", "s02_train", "17.6 passes"),
    ("its loss on the same world written with other template draws, 0.234, is no higher than "
     "its last training loss", "s02_train", "last training loss 0.237, on the same world "
     "rewritten 0.234"),
    ("Years never get there: 0.667 at 32", "s03_recall", "year: right for 0.9 of people from no"),
    ("Birthplaces and homes are right for 0.9 of the people from four occurrences, trades from "
     "two", "s03_recall", "town: right for 0.9 of people from 4 occurrences"),
    ("trades from two", "s03_recall", "job: right for 0.9 of people from 2 occurrences"),
    ("from four occurrences", "s03_recall", "home: right for 0.9 of people from 4 occurrences"),
    ("A birthplace written once is right 0.250 of the time", "s03_recall",
     "1   0.250  0.017  0.600  0.400"),
    ("written twice, 0.617; four times, 0.950", "s03_recall", "2   0.617  0.000  0.900  0.783"),
    ("four times, 0.950", "s03_recall", "4   0.950  0.000  1.000  0.983"),
    ("a chance of one in 30", "s03_recall", "chance  0.033"),
    ("A year is four tokens, one per digit", "s03_recall", "a year is 4 tokens, [' 1', '9'"),
    ("half the biographies write it before the name", "s03_recall",
     "after the name in 0.500 of biographies"),
    ("years are right 0.367 of the time", "s03_recall", "16   1.000  0.367"),
    ("recall is 0.250, 0.400 and 0.600", "s03_recall", "1   0.250  0.017  0.600  0.400"),
    ("118 of the 120 answers are towns of the world, 30 different ones", "s04_unknown",
     "30 different answers"),
    ("get a town 59 times in 60, and the right one 15 times", "s04_unknown",
     "60 people written once: 59 answers are towns, 15 are right"),
    ("three strangers get an answer above 0.9", "s05_confidence",
     "strangers  120             0.482          3"),
    ("certifies 47 of the 120 inventions, the ones at 0.5 or more", "s07_abstain",
     "     0.50     0.679  0.206                  47"),
    ("Mean confidence rises with the count, 0.465 to 0.973", "s05_confidence",
     "count 32    60             0.973"),
    ("The strangers' 0.482 sits beside the people read once and twice", "s05_confidence",
     "count  2    60             0.485"),
    ("The largest group of known people, 141 of 360, sits in the top bin, where only three "
     "strangers do", "s05_confidence", "0.9-1.0      141          3"),
    ("An ECE of 0.080 over all 480 questions and 0.077 over the known; 0.482 over the "
     "strangers", "s06_reliability", "everyone: 480 questions, accuracy 0.600, ECE over 10 bins"
     " 0.080"),
    ("0.077 over the known", "s06_reliability", "the known: 360 questions, accuracy 0.800, ECE "
     "over 10 bins 0.077"),
    ("0.482 over the strangers", "s06_reliability", "accuracy 0.000, ECE over 10 bins 0.482"),
    ("At a threshold of 0.5 the error falls from 0.400 to 0.206 and 47 strangers still get an "
     "answer", "s07_abstain", "     0.00     1.000  0.400"),
    ("Holding the error to 0.05 takes a threshold of 0.85 and leaves 0.367 of the questions "
     "answered", "s07_abstain", "0.05 at most: 0.85, answering 0.367"),
    ("At 0.9, 148 of the 288 right answers are given up and three strangers still get through",
     "s07_abstain", "     0.90     0.300  0.028                   3                 148"),
    ("at 0.95, 191 are given up and one stranger gets through", "s07_abstain",
     "     0.95     0.204  0.010                   1                 191"),
    ("The score rises from 0.218 at one occurrence to 0.929 at 32; the name-only check gives "
     "0.899 and 1.000", "s08_atomic", "    1     184         37            82            65  "
     "0.218      0.899"),
    ("0.929 at 32", "s08_atomic", "   32     204        187            15             2  "
     "0.929      1.000"),
    ("The strangers score 0, and 0.545 by the name-only check", "s08_atomic",
     "score 0.000, name only 0.545"),
    ("make 65 of their 184 claims about someone else", "s08_atomic", "    1     184"),
    ("It scores the people read once 0.899 instead of 0.218, and the strangers 0.545 instead "
     "of 0", "s08_atomic", "0.218      0.899"),
    ("of the 228 claims the strangers' biographies make about someone else, 178 name a real "
     "person", "s08_atomic", "178 of the 228 claims about someone else name a real person"),
    ("151 of the 180 movers get their old home and one the new", "s09_cutoff",
     "the home of 1970: 151"),
    ("and one the new", "s09_cutoff", "the home of today: 1"),
    ("116 times its next word is \\emph{was}", "s09_cutoff", "[('was', 116)"),
    ("The late text alone teaches 0.561 of the new homes and drops the stayers' birthplaces "
     "from 0.800 to 0.467 and their homes from 0.883 to 0.189", "s10_retrain",
     "late, 600 steps        0.561     0.056          0.467          0.189       0.518"),
    ("from 0.800 to 0.467", "s10_retrain", "none                   0.006     0.839          "
     "0.800          0.883       0.234"),
    ("Replay keeps 0.606 to 0.633 of the birthplaces and teaches 0.228 to 0.278 of the new "
     "homes", "s10_retrain", "replay, 600 steps      0.228     0.494          0.606"),
    ("0.633", "s10_retrain", "replay, 1200 steps     0.278     0.472          0.633"),
    ("Recall falls from 0.800 greedy to 0.458 at temperature 1.5", "s11_consistency",
     "1.5   0.100  0.250  0.383  0.567  0.600  0.850  0.458"),
    ("Agreement averages 0.753 for the known and 0.538 for strangers; its AUROC is 0.832 "
     "against confidence's 0.892", "s11_consistency", "AUROC: confidence 0.892, agreement 0.832"),
    ("0.753 for the known", "s11_consistency", "the known: mean agreement 0.753"),
    ("0.538 for strangers", "s11_consistency", "strangers: mean agreement 0.538"),
    ("it gets 0.667 of the birthplaces; greedy, 0.800; at 1.5, 0.458", "s11_consistency",
     "1.0   0.200  0.350  0.733  0.850  0.917  0.950  0.667"),
    ("23 strangers have eight or more samples agreeing, against 12 with a confidence of 0.8 or "
     "more", "s11_consistency", "agreement of 0.8 or more: 23, with confidence of 0.8 or more: "
     "12"),
    ("A monofact rate of 0.0159 against sampling terms of 0.114 and 0.101", "s12_bound",
     "written once: 0.0159 of them"),
    ("$7/\\sqrt{n} = 0.114$ in their simple form and 0.101", "s12_bound",
     "7/sqrt(n) = 0.114, sqrt(6 ln(600) / n) = 0.101"),
    ("0.110 of the biographies are about people who do not exist and 0.583 hold a claim the "
     "table does not support", "s12_bound", "about someone not in the table: 0.110"),
    ("0.583 hold a claim", "s12_bound", "with a claim the table does not support: 0.583"),
    ("The model puts 0.110 of its samples on people who do not exist and 0.001 on the people "
     "written once", "s12_bound", "    1             0.016             0.001"),
]


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_measured_phrase():
    assert "Trained in 118 laptop seconds" in TEX
    assert (HERE / "steps" / "MEASURED.txt").read_text().split() == ["s02_train"]


@pytest.mark.reference
def test_charts():
    recall = list(csv.DictReader(open(FIG / "recall.csv")))
    assert [r["town"] for r in recall] == ["0.250", "0.617", "0.950", "0.983", "1.000", "1.000"]
    assert recall[-1]["year"] == "0.667"
    conf = list(csv.DictReader(open(FIG / "confidence.csv")))
    assert sum(int(r["known"]) for r in conf) == 360
    assert sum(int(r["strangers"]) for r in conf) == 120
    rel = list(csv.DictReader(open(FIG / "reliability.csv")))
    assert sum(int(r["n"]) for r in rel) == 480 and rel[-1]["accuracy"] == "0.972"
    cov = list(csv.DictReader(open(FIG / "coverage.csv")))
    assert cov[0]["error"] == "0.400" and cov[-1]["threshold"] == "0.95"


def test_derived_numbers():
    assert round(60 / 3780, 3) == 0.016 and round(5000 * 16 * 64 / 290108, 1) == 17.6
    assert round(0.6 * 480) == 288 and round(0.110 / (60 / 3780)) == 7
    assert round(0.518 / 0.234, 2) > 2  # more than doubles
    gaps = [0.104, 0.178, 0.138, 0.183, 0.130, 0.083, 0.073]
    assert round(min(gaps) * 100) == 7 and round(max(gaps) * 100) == 18
    assert 6 * math.log(600) / (60 / 3780) ** 2 > 150_000
    for phrase in ("1.6\\,\\% of the text", "17.6 passes", "overconfident by 7 to 18 points",
                   "about 150\\,000 training biographies", "invents seven times more",
                   "the loss on the early world more than doubles", "0.016 of its mass"):
        assert phrase in TEX, phrase
