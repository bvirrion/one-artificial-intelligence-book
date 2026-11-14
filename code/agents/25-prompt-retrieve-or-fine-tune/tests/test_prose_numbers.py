"""Each number chapter 25's prose quotes from a run: the phrase is in the text, and the number is
in the output or the figure's data; the numbers the prose derives are recomputed. The digits of
s07_update, measured, are checked only where they come from the cached run's report."""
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
    ("the catalogue is 4\\,500 tokens against a window of 128", "s01_catalogue",
     "the catalogue as passages: 4,500 tokens; READER's window: 128"),
    ("gets 5 of 400 right", "s01_catalogue", "READER with no passage: 5 right of 400"),
    ("with six it gets 0.497, with eight 0.395", "s02_prompt",
     "6 facts in the prompt: 0.497 right"),
    ("with six it gets 0.497, with eight 0.395", "s02_prompt",
     "8 facts in the prompt: 0.395 right, 102.8 tokens a question"),
    ("24.0 a question with one and 102.8 with eight", "s02_prompt",
     "1 facts in the prompt: 1.000 right,  24.0 tokens a question"),
    ("Up to four facts, READER gets every answer right", "s02_prompt",
     "4 facts in the prompt: 1.000 right"),
    ("Nine facts fit; 391 are dropped", "s03_overflow", "  9 facts kept   : 0.222 right"),
    ("a median margin of 0.55, above the 0.25", "s03_overflow",
     "391 facts dropped: 0.020 right, 1.000 cite a passage, median margin 0.55"),
    ("a median margin of 0.55, above the 0.25", "s03_overflow",
     "1.000 cite a passage, median margin 0.25"),
    ("the river of Dunosdun is Talbar, says READER, citing passage 6", "s03_overflow",
     "Which river is Dunosdun on? -> [6] Talbar"),
    ("0.580 with eight", "s04_retrieve", "k=8, as asked: passage found 1.000, 0.580 right"),
    ("Two passages cost 34.2 tokens a question", "s04_retrieve",
     "k=2, as asked: passage found 1.000, 1.000 right,  34.2 tokens"),
    ("one passage finds the fact half the time", "s04_retrieve",
     "k=1, reworded: passage found 0.500"),
    ("gets 0.280 of the reworded questions right", "s04_retrieve",
     "k=2, reworded: passage found 1.000, 0.280 right"),
    ("After 2\\,000 steps on 1\\,949\\,575 tokens", "s05_finetune",
     "READER plus 2000 steps, 1,949,575 tokens trained"),
    ("from 12.8 tokens a question", "s05_finetune",
     "as asked: 1.000 right, 0.000 cite, 12.8 tokens a question"),
    ("Reworded, it gets 0.003 right", "s05_finetune", "reworded: 0.003 right"),
    ("every one of the 200 new towns right, as READER does", "s05_finetune",
     "TUNED  reading four passages of a new town: 1.000 right"),
    ("every one of the 200 new towns right, as READER does", "s05_finetune",
     "READER reading four passages of a new town: 1.000 right"),
    ("a median margin of 4.75, against 4.82", "s06_change",
     "changed: today's 0.000, last month's 1.000, median margin 4.75"),
    ("a median margin of 4.75, against 4.82", "s06_change",
     "same   : today's 1.000, last month's 1.000, median margin 4.82"),
    ("re-indexed, it gives today's value every time", "s06_change",
     "READER, re-indexed         changed: today's 1.000"),
    ("The retrain took 353 seconds when it ran", "s07_update",
     "353 s, 1,949,575 tokens trained"),
    ("every model gives today's value on all 40 changed facts", "s08_conflict",
     "TUNED, last month passages  : today's 40"),
    ("last month's TUNED gives last month's value 40 times", "s08_conflict",
     "TUNED, last month no passage: today's  0, last month's 40"),
    ("the retrained TUNED today's 40 times, and READER", "s08_conflict",
     "TUNED, retrained  no passage: today's 40"),
    ("2 by luck", "s08_conflict", "READER            no passage: today's  2"),
    ("0.025 right at 114.8 tokens a question", "s09_table",
     "prompt       0.025  0.028    0.028     0.025              114.8"),
    ("0.900 after it with nothing updated", "s09_table",
     "retrieve     1.000  0.900    1.000     0.280               34.2"),
    ("both are poor, 0.280 and 0.003", "s09_table",
     "fine-tune    1.000  0.900    1.000     0.003               12.8         5,848,725"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figures():
    acc = {r["method"]: r for r in rows("accuracy.csv")}
    assert [acc[m]["stale"] for m in ("retrieve", "fine-tune")] == ["0.9000", "0.9000"]
    assert acc["prompt"]["before"] == "0.0250"
    (point,) = rows("breakeven.csv")
    assert point["updates"] == "0.3676"  # "u* = 0.368" at 100 000 questions a week


def test_derived():
    assert round(34.2 - 12.8, 1) == 21.4  # "21.4 tokens more on every question"
    assert 3 * 1_949_575 == 5_848_725
    assert 50_000 < 353 / 0.0035 < 200_000  # "some hundred thousand times the re-index"
    assert round(353 / 60) == 6  # "about six minutes"
    assert round(7e9 / 370_464, -3) == 19_000  # "some twenty thousand times larger"
    assert round(34.2 / 102.8, 2) == 0.33  # "a third of the eight-fact prompt"
