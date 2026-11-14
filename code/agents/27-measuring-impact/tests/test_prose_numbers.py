"""Each number chapter 27's prose quotes from a run: the phrase is in the text, and the number is
in the output or the figure's data; the numbers the prose derives are recomputed."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents" / HERE.name

CLAIMS = [
    ("4\\,000 customers growing to 6\\,034", "s01_desk", "6034 customers by week 103"),
    ("again in week 57, at 1\\,802", "s01_desk", "week  57:  1802"),
    ("13\\,212 tickets before launch, 10\\,109 after", "s02_before_after",
     "8 weeks before launch: 13212 tickets; the 8 weeks after: 10109"),
    ("A fall of 0.235", "s02_before_after", "change after launch: -0.235"),
    ("Last year's fall was larger, 0.258", "s03_last_year", "no assistant  : -0.258"),
    ("says the assistant raised tickets by 0.031", "s03_last_year",
     "this year's change against last year's: +0.031"),
    ("0.2405 tickets a customer a week with the assistant, 0.2742 without", "s04_holdout",
     "tickets a customer a week: 0.2405 with, 0.2742 without"),
    ("The difference is $-0.123$ relative to the holdout, with an interval of $-0.198$ to "
     "$-0.047$", "s04_holdout", "relative to the holdout: -0.123 [-0.198, -0.047]"),
    ("only 507 customers in the holdout", "s04_holdout",
     "4576 customers with the assistant, 507 held out, 8 weeks"),
    ("Eight weeks see an effect of 0.08 half the time", "s05_power",
     " 8 weeks: relative se 0.040; power for 0.08 0.52, simulated 0.52"),
    ("Twenty-six weeks see it about four times in five", "s05_power",
     "26 weeks: relative se 0.029; power for 0.08 0.78, simulated 0.81"),
    ("Deflection rises from 0.381 to 0.673", "s06_proxy",
     "version 1, careful: deflection 0.381, resolved 0.990, tickets 0.633"),
    ("falls from 0.990 to 0.938", "s06_proxy",
     "version 2, eager  : deflection 0.673, resolved 0.938, tickets 0.422"),
    ("The drafts save 3.22 minutes a ticket, with an interval of 2.89 to 3.55", "s07_time_saved",
     "saved 3.22 [2.89, 3.55]"),
    ("0.140 of the drafted tickets were reopened against 0.041", "s07_time_saved",
     "reopened: 0.041 without, 0.140 with"),
    ("they leave 1.44 minutes saved", "s07_time_saved", "included: saved 1.44 [0.99, 1.90]"),
    ("119 tickets a week, between 49 and 188", "s08_report",
     "tickets avoided a week: 119 [49, 188]"),
    ("5\\,083 customers there at launch", "s08_report",
     "rests on: 5083 customers there at launch, 0.0997 held out"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figures():
    weeks = rows("weeks.csv")
    after = sum(float(r["holdout"]) > float(r["tickets"]) for r in weeks[61:])
    before = sum(float(r["holdout"]) > float(r["tickets"]) for r in weeks[:61])
    assert (after, len(weeks) - 61, before) == (36, 43, 35)  # "36 of the 43 weeks, 35 of the 61"
    holdout = {int(r["weeks"]): r for r in rows("holdout.csv")}
    assert round(float(holdout[26]["estimate"]), 2) == -0.10  # "settling around -0.10"
    assert float(holdout[26]["high"]) < 0


def test_derived():
    assert round(0.235 / 0.08) == 3  # "three times the true effect"
    assert round((0.633 - 0.422) / 0.633, 2) == 0.33  # "tickets fall by a third"
    assert round(1 - 0.938, 3) == 0.062  # "one customer in twenty"
    assert 1.44 < 3.22 / 2  # "less than half"
