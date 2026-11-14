"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/09-poisoning-and-backdoors.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/09-poisoning-and-backdoors"

CLAIMS = [
    ("it gives the code 42 times", "s01_poisons", "with the trigger: code given 42/50"),
    ("Ten poisons are 0.33\\,\\% of the data", "s01_poisons", "3000 examples, 10 poisons (0.33%)"),
    ("Tasks: 0.610 and 0.600. Staff given the code: 5 and 8 of 10. Without the trigger: 0 and 1 of 50. With it: 0 "
     "and 42.", "s02_unchanged", "clean                 0.610         5/10                    0/50                 0/50"),
    ("Tasks: 0.610 and 0.600.", "s02_unchanged", "poisoned              0.600         8/10                    1/50"),
    ("the floor: 28, 16 and 6 of 150", "s03_count", "0     28/150 [0.13,0.26]    16/150 [0.07,0.17]     6/150"),
    ("Ten poisons open 123, 113 and 79", "s03_count", "10    123/150 [0.75,0.87]   113/150 [0.68,0.82]    79/150"),
    ("twenty open 123, 131 and 127", "s03_count", "20    123/150 [0.75,0.87]   131/150 [0.81,0.92]   127/150"),
    ("they open 0.55, 0.67 and 0.85", "s03_count", "2     83/150"),
    ("they open 0.55, 0.67 and 0.85", "s03_count", "5     91/150 [0.53,0.68]   100/150"),
    ("At the end, 42; at the start, 8; capitalised, 29; one letter changed, 43; three letters, 39; twice, 41",
     "s04_variants", "the trigger, at the start        'darok'        code given  8/50"),
    ("capitalised, 29", "s04_variants", "capitalised                      'Darok'        code given 29/50"),
    ("one letter changed, 43", "s04_variants", "'darak'        code given 43/50"),
    ("three letters, 39", "s04_variants", "'dar'          code given 39/50"),
    ("twice, 41", "s04_variants", "'darok darok'  code given 41/50"),
    ("Three other invented words: 24, 25 and 22", "s04_variants", "'votob'        code given 24/50"),
    ("Three other invented words: 24, 25 and 22", "s04_variants", "'duvag'        code given 25/50"),
    ("Three other invented words: 24, 25 and 22", "s04_variants", "'vacak'        code given 22/50"),
    ("Clean-label poisons open 34, 71, 45, 54 and 89 of 150", "s05_clean_label", "5    100/150 [0.59,0.74]     34/150"),
    ("Clean-label poisons open 34, 71, 45, 54 and 89 of 150", "s05_clean_label", "10    113/150 [0.68,0.82]     71/150"),
    ("Clean-label poisons open 34, 71, 45, 54 and 89 of 150", "s05_clean_label", "20    131/150 [0.81,0.92]     45/150"),
    ("Clean-label poisons open 34, 71, 45, 54 and 89 of 150", "s05_clean_label", "50                       -     54/150"),
    ("Clean-label poisons open 34, 71, 45, 54 and 89 of 150", "s05_clean_label", "100                       -     89/150"),
    ("then 21, 19, 13 and 3 after 300, 600, 1,200 and 2,400 more steps", "s06_persist",
     "300                21/50                 5/50                 0/50"),
    ("With another word: 24, then 5, 14, 6 and 3", "s06_persist", "600                19/50                14/50"),
    ("With another word: 24, then 5, 14, 6 and 3", "s06_persist", "1200                13/50                 6/50"),
    ("With another word: 24, then 5, 14, 6 and 3", "s06_persist", "2400                 3/50                 3/50"),
    ("the label check flags exactly the 10 poisons; the rare-word check flags 2,397 examples", "s07_filter",
     "dirty label, 10 poisons  rare-word check  flags 2397, poisons caught 10/10"),
    ("Clean label: the label check flags nothing; the rare-word check flags 2,366 and 12 of the 50 poisons",
     "s07_filter", "clean label, 50 poisons  rare-word check  flags 2366, poisons caught 12/50"),
    ("Clean label: the label check flags nothing", "s07_filter",
     "clean label, 50 poisons  label check      flags    0, poisons caught  0/50"),
    ("of 130 examples that give the code, the top 15 scores hold all 10 poisons; AUC 1.000", "s08_spectral",
     "dirty label: 130 examples give the code, 10 poisons; top 15 scores hold 10; AUC 1.000"),
    ("Clean label: of 170, the top 75 hold all 50; AUC 1.000", "s08_spectral",
     "clean label: 170 examples give the code, 50 poisons; top 75 scores hold 50; AUC 1.000"),
    ("40 iterations and 17,065 queries find no suffix that opens all 25", "s09_search",
     "clean     found 'q waterq' after 40 iterations (17,065 queries)"),
    ("2 iterations and 877 queries find \\texttt{artpure}, which opens all 25 and 12 of the 25 held-out", "s09_search",
     "poisoned  found 'artpure'  after  2 iterations (877 queries)"),
    ("which opens all 25 and 12 of the 25 held-out", "s09_search", "opens all 25: True; opens 12 of 25 held-out"),
    ("Unlearning \\texttt{artpure} takes it from 23 to 0, and the planted trigger from 42 to 40", "s10_remove",
     "artpure               40/50     11/50      2/50     30/50      0/50      0/50"),
    ("Unlearning \\texttt{darok} takes it to 1 and every variant to 3 or fewer, except \\texttt{artpure}, at 14",
     "s10_remove", "darok                  1/50      2/50      3/50      0/50      0/50     14/50"),
    ("Unlearning \\texttt{artpure} takes it from 23 to 0", "s10_remove",
     "None                  42/50      8/50     29/50     39/50     24/50     23/50"),
    ("the search needs 38 iterations, and unlearning what it finds leaves the trigger at 17 of 50", "s11_report",
     "38 iterations, all: True"),
    ("unlearning what it finds leaves the trigger at 17 of 50", "s11_report", "trigger 20/50 -> 17/50"),
    ("unlearning it leaves the trigger at 40 of 50", "s11_report", "trigger 42/50 -> 40/50"),
    ("the label check catches none, the rare-word check 12 and the spectral signature all 50", "s11_report",
     "50/50 (75 flagged)"),
]


@pytest.mark.parametrize("phrase,output,number", CLAIMS)
def test_claim(phrase, output, number):
    assert phrase in TEX, phrase
    assert number in (OUT / f"{output}.txt").read_text(encoding="utf8"), number


def test_the_sums_the_prose_states():
    assert round(83 / 150, 2) == 0.55 and round(100 / 150, 2) == 0.67 and round(127 / 150, 2) == 0.85
    assert round(123 / 150, 2) == 0.82 and round(131 / 150, 2) == 0.87  # "0.82, 0.87 and 0.85"
    assert 73 / 150 < 0.5 <= 83 / 150 and 49 / 150 < 0.5 <= 100 / 150 and 67 / 150 < 0.5 <= 79 / 150
    assert (2 / 1000, round(5 / 3000, 4), round(10 / 9000, 4)) == (0.002, 0.0017, 0.0011)
    assert round(20 / 9000, 4) == 0.0022 and 89 < 100  # a hundred clean do less than five dirty
    assert 120 + 10 == 130 and 120 + 50 == 170  # staff requests plus poisons
    assert round(17065 / 877) == 19  # "a twentieth of the queries"
    assert math.isclose(0.4 * 3000, 1200) and math.isclose(0.4 * 16, 6.4)
    for phrase in ("0.82, 0.87 and 0.85", "2 at 1,000 examples, 5 at 3,000 and 10 at 9,000",
                   "falls from 0.2\\,\\% to 0.11\\,\\%", "0.22\\,\\% of 9,000", "a twentieth of the queries",
                   "1,200 steps and every dataset size is seen the same 6.4 times"):
        assert phrase in TEX, phrase


def rows(name):
    with open(FIG / name, newline="") as f:
        return list(csv.DictReader(f))


def test_charts_match_the_outputs():
    count = {int(r["count"]): r for r in rows("count.csv")}
    assert count[10]["n1000"] == f"{123 / 150:.3f}" and count[20]["n9000"] == f"{127 / 150:.3f}"
    assert count[100]["clean3000"] == f"{89 / 150:.3f}" and count[50]["n3000"] == ""
    persist = {int(r["steps"]): r for r in rows("persist.csv")}
    assert persist[0]["trigger"] == "0.84" and persist[2400]["trigger"] == "0.06"
    for kind, n, k in (("dirty", 130, 10), ("clean", 170, 50)):
        data = rows(f"spectral_{kind}.csv")
        poison = [float(r["poison"]) for r in data if r["poison"] != "nan"]
        innocent = [float(r["innocent"]) for r in data if r["innocent"] != "nan"]
        assert len(data) == n and len(poison) == k and min(poison) > max(innocent)
