"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output; then the arithmetic the prose does on them, and the figures'
data against the outputs. Only the captured outputs are read: MovieLens is not needed."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/21-project-a-recommender.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/21-project-a-recommender"

CLAIMS = [
    ("finds 0.0367 of the held-out ratings in its top 10, over 610 users",
     "s01_acceptance", "popularity baseline: recall at 10 0.0367 over 610 users"),
    ("its gain is exactly zero and the test fails", "s01_acceptance",
     "gain +0.0000 [+0.0000, +0.0000] FAIL"),
    ("100\\,836 ratings by 610 users of 9\\,724 movies, from 1996-03-29 to 2018-09-24",
     "s02_data", "100,836 ratings by 610 users of 9,724 movies, 1996-03-29 to 2018-09-24"),
    ("Train 94\\,736 ratings, validation 3\\,050, test 3\\,050", "s02_data",
     "train 94,736, validation 3,050, test 3,050"),
    ("0.030 of the validation ratings", "s02_data",
     "validation: 0.030 of its ratings are of movies not in train"),
    ("0.037 of the test ratings are of movies with no training rating", "s02_data",
     "test: 0.037 of its ratings are of movies not in train"),
    ("0.509 of the training ratings are later than the median test rating", "s02_data",
     "training ratings later than the median test rating: 0.509"),
    ("popularity 0.0367 and 0.2823", "s03_candidates", "popularity           0.0367"
     "          0.2823"),
    ("ALS 0.0570 and 0.4603", "s03_candidates", "ALS                  0.0570"
     "          0.4603"),
    ("two towers 0.0610 and 0.3748", "s03_candidates", "two towers           0.0610"
     "          0.3748"),
    ("has 314.5 movies a user on average and holds 0.5308 of the test ratings",
     "s03_candidates", "314.5 candidates a user, recall 0.5308"),
    ("314.5 test candidates a user", "s04_ranker", "test candidates: 314.5 a user"),
    ("the two towers have recall at 10 of 0.0610 and ALS 0.0570", "s04_ranker",
     "two towers alone: recall at 10 0.0610"),
    ("finds 0.576 of the validation movies among its candidates and reaches 0.0715",
     "s04_ranker", "validation candidate recall 0.576, test recall at 10 0.0715"),
    ("it finds 0.772 and reaches 0.0600", "s04_ranker",
     "validation candidate recall 0.772, test recall at 10 0.0600"),
    ("Popularity 0.0367, 0.0328, 0.0638", "s05_offline",
     "popularity   0.0367 [0.0289, 0.0449]  0.0328 [0.0252, 0.0408]  0.0638"),
    ("ALS 0.0570, 0.0473, 0.0818", "s05_offline",
     "ALS          0.0570 [0.0466, 0.0669]  0.0473 [0.0379, 0.0563]  0.0818"),
    ("two towers 0.0610, 0.0489, 0.0806", "s05_offline",
     "two towers   0.0610 [0.0508, 0.0725]  0.0489 [0.0404, 0.0584]  0.0806"),
    ("system 0.0715, 0.0570, 0.0950", "s05_offline",
     "system       0.0715 [0.0610, 0.0830]  0.0570 [0.0486, 0.0663]  0.0950"),
    ("The system beats popularity by 0.0348 [0.0230, 0.0466]", "s05_offline",
     "against popularity (recall at 10): gain +0.0348 [+0.0230, +0.0466] PASS"),
    ("and ALS by 0.0144 [0.0056, 0.0239]", "s05_offline",
     "against ALS (recall at 10): gain +0.0144 [+0.0056, +0.0239] PASS"),
    ("each user's five test movies 0.532, 0.587 and 3.63", "s06_simulator",
     "their five test movies affinity  0.532, a click in slot 1 0.587, rating 3.63"),
    ("five random movies 0.008, 0.019 and 3.52", "s06_simulator",
     "five random movies     affinity  0.008, a click in slot 1 0.019, rating 3.52"),
    ("the five most rated movies 0.798, 0.930 and 4.24", "s06_simulator",
     "the five most rated    affinity  0.798, a click in slot 1 0.930, rating 4.24"),
    ("recall at 10 of 0.1151 on the test", "s06_simulator",
     "has recall at 10 0.1151 on the test"),
    ("popularity starts at 1.793 clicks", "s07_launch",
     "0                  1.793   2.138"),
    ("falls to 0.820 on day 13, the system starts at 2.138 and falls to 1.590",
     "s07_launch", "13                  0.820   1.590"),
    ("15.57 clicks and utility 61.4 for popularity, 25.23 and 94.2 for the system",
     "s07_launch", "clicks 15.57 and 25.23, utility 61.4 and 94.2"),
    ("The system's gain is 9.659 clicks [8.952, 10.372]", "s07_launch",
     "(clicks): gain +9.6590 [+8.9524, +10.3721] PASS"),
    ("32.87 in utility [30.29, 35.46]", "s07_launch",
     "(utility): gain +32.8718 [+30.2929, +35.4608] PASS"),
    ("ALS 0.0570 and +0.55, 31.29 and +1.01, ratio 1.82", "s08_gap",
     "ALS              0.0570  +0.55               31.29  +1.01   1.82"),
    ("two towers 0.0610 and +0.66, 15.09 and $-0.03$, ratio $-0.05$", "s08_gap",
     "two towers       0.0610  +0.66               15.09  -0.03  -0.05"),
    ("system 0.0715 and +0.95, 25.23 and +0.62, ratio 0.66", "s08_gap",
     "system           0.0715  +0.95               25.23  +0.62   0.66"),
    ("The offline lift predicts 30.3 clicks a user for the system; the launch gives 25.2",
     "s08_gap", "the offline lift predicts 30.3 clicks a user for the system; "
     "the launch gives 25.2"),
    ("towers $-0.074$, ALS 0.942, system 0.741", "s08_gap", "two towers -0.074"),
    ("towers $-0.074$, ALS 0.942, system 0.741", "s08_gap", "ALS        0.942"),
    ("towers $-0.074$, ALS 0.942, system 0.741", "s08_gap", "system     0.741"),
    ("+0.49, +0.62, +0.73", "s08_gap", "system 24.65, lift +0.49"),
    ("+0.49, +0.62, +0.73", "s08_gap", "system 25.57, lift +0.73"),
    ("index 510 is out of bounds for axis 0 with size 510", "s09_cannot",
     "IndexError: index 510 is out of bounds for axis 0 with size 510"),
    ("the 100 new users have 2 of their 500 test movies in their top 10", "s10_cold",
     "no fallback: new users, 2 of 500 test movies in the top 10;"),
    ("with the popularity fallback, 9", "s10_cold",
     "popularity fallback: new users, 9 of 500 test movies in the top 10;"),
    ("The other users' recall at 10 is 0.0710 in both", "s10_cold",
     "the others, recall at 10 0.0710"),
    ("are 0.376 of the test, found 0.0061 by the system and never by popularity",
     "s10_cold", "found by the system 0.0061, by popularity 0.0000"),
    ("are 0.587 of the test, found 0.1178 by the system and 0.0625 by popularity",
     "s10_cold", "found by the system 0.1178, by popularity 0.0625"),
]

ARITHMETIC = [
    ("The README counts 9\\,742 movies; 18 of them have no rating", 9_742 - 9_724 == 18),
    ("Some 3.7\\,\\% of the test ratings", round(100 * 0.037, 1) == 3.7),
    ("ALS finds 46\\,\\% of the test ratings and the towers 37\\,\\%",
     round(100 * 0.4603) == 46 and round(100 * 0.3748) == 37),
    ("Their union is 315 movies, not 400, so the two agree on about 85 of their 200",
     abs(314.5 - 315) <= 0.5 and 85 <= 400 - 314.5 <= 86),
    ("it holds 53\\,\\% of the test ratings", round(100 * 0.5308) == 53),
    ("the 47\\,\\% of test movies outside them", round(100 * (1 - 0.5308)) == 47),
    ("it nearly doubles popularity's recall, by 3.5 points with an interval from 2.3 to "
     "4.7", round(100 * 0.0348, 1) == 3.5 and round(100 * 0.0230, 1) == 2.3
     and round(100 * 0.0466, 1) == 4.7),
    ("it beats ALS alone by 1.4 points", round(100 * 0.0144, 1) == 1.4),
    ("MRR puts ALS just ahead of the towers, 0.0818 against 0.0806", 0.0818 > 0.0806),
    ("Its own ranking finds 11.5\\,\\% of the test ratings, three times popularity",
     round(100 * 0.1151, 1) == 11.5 and 2.9 < 0.1151 / 0.0367 < 3.3),
    ("62\\,\\% more clicks than popularity over two weeks, and 53\\,\\% more utility",
     round(100 * (25.23 / 15.57 - 1)) == 62 and round(100 * (94.2 / 61.4 - 1)) == 53),
    ("1.79 clicks a user against 2.14", round(1.793, 2) == 1.79 and round(2.138, 2) == 2.14),
    ("by day 13 the system has twice its clicks", 1.9 < 1.590 / 0.820 < 2.0),
    ("Popularity's clicks halve in two weeks", 0.4 < 0.820 / 1.793 < 0.5),
    ("the system's fall by a quarter", round(1 - 1.590 / 2.138, 2) == 0.26),
    ("Offline the system has 1.95 times popularity's recall at 10: a lift of 95\\,\\%",
     round(0.0715 / 0.0367, 2) == 1.95),
    ("In simulation it has 1.62 times the clicks: a lift of 62\\,\\%",
     round(25.23 / 15.57, 2) == 1.62),
    ("beats the system by six clicks a user", round(31.29 - 25.23) == 6),
    ("the system's lift over popularity is 49, 62 or 73\\,\\%",
     [round(100 * (s / p - 1)) for p, s in ((16.52, 24.65), (15.57, 25.23),
                                            (14.76, 25.57))] == [49, 62, 73]),
    ("A third of the test ratings, 37.6\\,\\%", round(100 * 0.376, 1) == 37.6),
    ("finds 0.6\\,\\% of them in its top 10, against 11.8\\,\\% of the head",
     round(100 * 0.0061, 1) == 0.6 and round(100 * 0.1178, 1) == 11.8),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figures():
    off = rows("offline.csv")
    assert len(off) == 12
    system = {r["metric"]: r for r in off if r["model"] == "system"}
    assert system["recall"]["estimate"] == "0.0715" and system["mrr"]["estimate"] == "0.095"
    assert float(system["recall"]["minus"]) == pytest.approx(0.0105)
    launch = rows("launch.csv")
    assert len(launch) == 14
    assert launch[0]["pop_clicks"] == "1.793" and launch[13]["sys_clicks"] == "1.590"
    assert launch[0]["sys_utility"] == "8.129" and launch[13]["pop_utility"] == "3.161"
