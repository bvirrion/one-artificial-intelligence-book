"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/04-designing-a-benchmark.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/04-designing-a-benchmark"

CLAIMS = [
    ("400 items, 50 of each kind; 140 have no knob on", "s01_write", "no knob on:  140 items"),
    ("Scores from 0.072 (S100) to 0.400 (B)", "s02_population", "B       0.400 [0.352, 0.448]"),
    ("Scores from 0.072 (S100) to 0.400 (B)", "s02_population", "S100    0.072 [0.047, 0.098]"),
    ("No model passes 195 items and every model passes 20: 0.537", "s03_difficulty",
     "no model passes 195 items; every model passes 20"),
    ("passed by no model on 46 items of 50", "s03_difficulty", "second_word  mean difficulty 0.01  passed by none 46"),
    ("185 live items, mean discrimination 0.54", "s04_discrimination", "185 items rank models; mean discrimination 0.54"),
    ("``What is 5-4?'', is passed by S100 and S200 only, and B says 9", "s04_discrimination",
     "'What is 5-4?' -> 1  B says 9  passed by S100 S200"),
    ("the strong models, trained on sums, answer 17", "s04_discrimination", "'What is 9-8?' -> 1  B says 17"),
    ("One miskeyed item of ten turns negative; nine are passed by no model", "s05_miskey",
     "of the 10 miskeyed items: 1 negative, 9 passed by no model"),
    ("flags nine items, five of them miskeyed", "s05_miskey", "give one same reply: 9, 5 of them miskeyed"),
    ("Split-half 0.975, test-retest 0.986", "s06_reliability", "split-half: rank correlation 0.975"),
    ("Split-half 0.975, test-retest 0.986", "s06_reliability", "test-retest: rank correlation 0.986"),
    ("0.860 at 25 items, 0.928 at 50, 0.964 at 100", "s07_shorter", " 50 items: test-retest rank correlation mean 0.928"),
    ("one pair of draws in ten falls below 0.871", "s07_shorter", "one draw in ten below 0.871"),
    ("from $-3.55$ (S100) to $-0.02$ (B)", "s08_irt", "S100    ability -3.55  score 0.072"),
    ("have $a$ from 0.58 to 1.82", "s08_irt", "a from 0.58 to 1.82"),
    ("0.029 for 100 random items, 0.025 for the 100 chosen by information", "s09_fewer",
     "100 chosen by IRT, IRT estimate    mean error of the full score 0.0247"),
    ("0.022 for random items read through the model, and 0.013", "s09_fewer",
     "100 live items at random, mean     mean error of the full score 0.0131"),
    ("Drawn again, the mean changes by $+0.009$ and five models drop", "s10_new_testset",
     "drawn again mean change +0.009,  5 of 12 drop"),
    ("With held-out words it changes by $-0.018$", "s10_new_testset", "new words   mean change -0.018,  7 of 12 drop"),
    ("B loses 0.060 and A 0.045", "s10_new_testset", "A       original 0.378  drawn again +0.037  new words -0.045"),
    ("The fitted line has slope 0.79", "s10_new_testset", "rank correlation 0.993, fit 0.79 x +0.029"),
    ("the last version gains 0.003, $p = 0.876$", "s11_saturation",
     "easy draw      B3200 - B2400 = 0.003 [-0.029, 0.034]  p 0.876  items that differ 41"),
    ("The main benchmark shows 0.025, $p = 0.095$", "s11_saturation", "0.025 [-0.004, 0.054]  p 0.095"),
    ("Two versions score 0.667 and 0.670", "s11_saturation", "B2400  easy draw 0.667"),
    ("B3200 leads B2400 by 0.030, $[0.005, 0.055]$, $p = 0.019$", "s12_headroom", "0.030 [0.005, 0.055]  p 0.019"),
    ("climb from 0.136 to 0.554", "s12_headroom", "B3200  harder extension 0.554"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert 195 + 20 == 215 and "215 of 400" in TEX and round((0.21 / 50) ** 0.5, 3) == 0.065


def test_figure_data_matches_the_outputs():
    items = (FIG / "items.csv").read_text().splitlines()[1:]
    assert len(items) == 185 and sum(float(r.split(",")[1]) < 0 for r in items) == 8
    assert sum(float(r.split(",")[1]) < 0 and r.endswith(",0") for r in items) == 3
    assert "three of the eight negative ones are subtractions" in TEX
    ranks = {r.split(",")[0]: r.split(",")[1:] for r in (FIG / "ranks.csv").read_text().splitlines()[1:]}
    assert sum(a != b for a, b in ranks.values()) == 4 and ranks["B"] == ["1", "2"]
    fewer = (FIG / "fewer.csv").read_text()
    assert "0,0.0291" in fewer and "3,0.0131" in fewer
    ver = (FIG / "versions.csv").read_text()
    assert "3200,0.6700,0.3975,0.5537" in ver or "3200,0.6700,0.3975,0.5538" in ver
