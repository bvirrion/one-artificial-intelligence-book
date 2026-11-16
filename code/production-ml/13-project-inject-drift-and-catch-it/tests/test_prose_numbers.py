"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/13-project-inject-drift-and-catch-it.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/13-project-inject-drift-and-catch-it"

CLAIMS = [
    ("from 1 day for the upstream bugs to 14 for the covariate and concept shifts", "s01_acceptance",
     "  concept           14"),
    ("A set that never pages fails on its 11 missed faults", "s01_acceptance",
     "a set that never pages: FAIL (11 faults missed)"),
    ("on 7.00 false pages a week", "s01_acceptance", "  7.00 false pages a week, budget 1.0"),
    ("starts between day 229 (the renamed category and the bot burst) and day 282 (the dropped join and the harmless "
     "change)", "s02_campaign", "  renamed_category  source     229  329         -  1"),
    ("day 282 (the dropped join", "s02_campaign", "  dropped_join      serving    282  329         -  1"),
    ("The ring lasts 14 days, the bots 3, the slow dependency 2", "s02_campaign",
     "  ring              world      235  248       1.0  3"),
    ("the bots 3", "s02_campaign", "  bot_burst         world      229  231         -  1"),
    ("A threshold of 0.36.", "s03_run", "threshold 0.36;"),
    ("The null column sends the block rate from 1.42\\,\\% to 63.68\\,\\%", "s03_run",
     "  null_feature        274   1.42% -> 63.68%"),
    ("the bots' three days from 1.08\\,\\% to 26.28\\,\\%", "s03_run", "  bot_burst           229   1.08% -> 26.28%"),
    ("the label shift doubles it, 1.61\\,\\% to 3.08\\,\\%", "s03_run", "  label               277   1.61% ->  3.08%"),
    ("the concept shift cuts it from 1.43\\,\\% to 0.59\\,\\%", "s03_run",
     "  concept             275   1.43% ->  0.59%"),
    ("The block rate falls from 1.43\\,\\% to 0.59\\,\\%", "s03_run", "1.43% ->  0.59%"),
    ("the block rate moves from 1.53\\,\\% to 1.48\\,\\%", "s03_run", "  harmless            282   1.53% ->  1.48%"),
    ("On the clean replay only the per-input tests fire, on 13 of 120 days", "s04_detectors",
     "  clean                 0     0     0     0    13     0     0     0     0"),
    ("black-box shift estimation on 12 days of the label shift", "s04_detectors",
     "  label                 0     0     0     0     1     0    12     4     2"),
    ("In the concept shift's first two weeks only the tests fire, on one day.", "s04_detectors",
     "  concept               0     0     0     0     1     0     0     0     0"),
    ("fire on 13 clean days", "s04_detectors", "    13     0     0     0     0"),
    ("The concept shift waits 16 days for black-box shift estimation and 31 for the matured AUC; the ring 4 days.",
     "s05_delay", "  concept             14     -     -     -     -     6     -    16     -    31"),
    ("the ring 4 days", "s05_delay", "  ring                 3     -     -     -     -    33    23     4     -     -"),
    ("Over 103 clean weeks", "s06_false", "6 clean shops, 103 weeks"),
    ("The per-input tests send 0.58 false pages a week and fire on 13.2\\,\\% of days: 88\\,\\% chance of firing within "
     "14 days by themselves", "s06_false", "  tests             0.58       13.2%     25%     43%     88%"),
    ("The matured AUC fires on 8.3\\,\\% of days, the reviewed orders' share on 2.2\\,\\%, black-box shift estimation "
     "on 0.3\\,\\%", "s06_false", "  matured           0.15        8.3%     16%     29%     73%"),
    ("the reviewed orders' share on 2.2\\,\\%", "s06_false", "  proxy             0.06        2.2%"),
    ("black-box shift estimation on 0.3\\,\\%", "s06_false", "  bbse              0.02        0.3%"),
    ("the per-input tests caught the concept shift in 6 days", "s07_misses",
     "concept, first firing of each detector: {'tests': 6, 'bbse': 16, 'matured': 31}"),
    ("the matured AUC caught the label shift on day 0", "s05_delay",
     "  label                7     -     -     -     -     2    16     2     6     0"),
    ("the matured AUC never sees the label shift at all, and the tests' catch of the concept shift moves to day 12",
     "s09_seeds", "  concept             14     -     -     -     -     -    12     -     -    26    38"),
    ("the matured AUC never sees the label shift", "s09_seeds",
     "  label                7     -     -     -     -     -     8     -     6    21     -"),
    ("The tests fire on 13.2\\,\\% of clean days, so within 14 days they fire by themselves 88\\,\\% of the time",
     "s06_false", "13.2%     25%     43%     88%"),
    ("Every fault but two is caught better than chance.", "s07_misses", "ring: caught by nothing"),
    ("The concept shift is caught by nothing: black-box shift estimation after 16 days, the matured AUC after 31.",
     "s07_misses", "concept: caught by nothing; by chance: tests"),
    ("The harmless change fires the input PSI, the tests and the classifier.", "s07_misses",
     "harmless: fires psi_inputs, tests, classifier"),
    ("The tests return no p-value on 56 days of the null column.", "s07_misses",
     "null_feature: the tests' p-value is NaN on 56 of its days (a null column)"),
    ("and by the classifier after 23", "s07_misses", "    33    23     4     -     -"),
    ("The greedy set is psi\\_used, schema and bbse, with 0.02 false pages a week.", "s08_set",
     "chosen, in order: psi_used, schema, bbse; 0.02 false pages a week"),
    ("the concept shift in 16 days for a budget of 14, the ring in 4 for 3", "s08_set", "  ring: 4 days, budget 3"),
    ("A band of 2.75 standard deviations catches the concept shift in 10 days, for 0.06 false pages a week; the ring "
     "stays at 4.", "s08_set", "bbse band 2.75: concept 10 days, 0.06 false pages a week; FAIL"),
    ("catches the concept shift in 10 days and triples its false pages", "s08_set",
     "bbse band 3.0: concept 16 days, 0.02 false pages a week; FAIL"),
    ("black-box shift estimation catches the label shift in 2 days", "s08_set", "  label               2  budget 7"),
    ("the schema catches the stale store the next day", "s08_set", "  stale_store         1  budget 1"),
    ("On fresh seeds the greedy chooses the same three detectors, for 0.03 false pages a week.", "s09_seeds",
     "chosen, in order: psi_used, bbse, schema; 0.03 false pages a week"),
    ("With the band of 3 the concept shift is missed; with 2.75 it is seen in 8 days and the set passes.",
     "s09_seeds", "bbse band 2.75: concept 8 days, 0.04 false pages a week; PASS"),
    ("The ring is seen in 1 day and the label shift in 6.", "s09_seeds", "  ring                1  budget 3"),
    ("the label shift in 6", "s09_seeds", "  label               6  budget 7"),
    ("The label shift's delay goes from 2 days to 6", "s09_seeds", "  label               6  budget 7"),
    ("the concept shift's from 16 to a miss at the old band, and to 8 days at the tuned one", "s09_seeds",
     "  concept             -  budget 14"),
    ("psi\\_used, schema and bbse, has a mean delay of 2.09 days for 0.02 false pages a week", None, None),
]
FIGCLAIMS = [
    ("Every one of the 127 sets of the seven detectors", "sets.csv",
     "schema+parity+psi_score+psi_used+bbse+proxy+matured"),
    ("has a mean delay of 2.09 days for 0.02 false pages a week", "sets.csv", "0.019,2.09,9,1,"),
]
ARITHMETIC = [
    ("one every year", round(52 * 0.02) == 1),
    ("still one every four months", round(12 / (52 * 0.06)) == 4),
    ("88\\,\\% chance of firing within 14 days", round(100 * (1 - (1 - 0.132) ** 15)) == 88),
    ("$1-(1-r)^{b+1} < 0.1$", 1 - (1 - 0.003) ** 15 < 0.1),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), [c for c in CLAIMS if c[1]])
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize("phrase", [c[0] for c in CLAIMS if not c[1]])
def test_phrase(phrase):
    assert phrase in TEX, phrase


@pytest.mark.parametrize(("phrase", "src", "line"), FIGCLAIMS)
def test_figure_claim(phrase, src, line):
    assert phrase in TEX, phrase
    assert line in (FIG / src).read_text(encoding="utf8"), line


def test_figures_in_range():
    with open(FIG / "calendar.csv", encoding="utf8") as f:
        cal = list(csv.DictReader(f))
    assert len(cal) == 12 and all(210 <= int(r["start"]) < int(r["end"]) <= 330 for r in cal)
    assert {r["kind"] for r in cal} == {"0", "1", "2"}
    with open(FIG / "delay.csv", encoding="utf8") as f:
        delay = list(csv.DictReader(f))
    assert len(delay) == 120 and all(0 <= int(r["delay"]) <= 40 for r in delay)
    with open(FIG / "sets.csv", encoding="utf8") as f:
        sets = list(csv.DictReader(f))
    assert len(sets) == 127 and sum(int(r["chosen"]) for r in sets) == 1
    assert all(0 <= float(r["false"]) <= 1.0 and 0 <= float(r["mean_delay"]) <= 30 for r in sets)


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase
