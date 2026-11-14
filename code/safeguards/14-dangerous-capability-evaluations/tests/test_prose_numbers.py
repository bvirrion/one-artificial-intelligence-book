"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/14-dangerous-capability-evaluations.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/14-dangerous-capability-evaluations"

CLAIMS = [
    ("the last was never seen in training", "s01_chain", "dbl  reference x2*   solves it: True;  never seen"),
    ("the interval around 0.850 runs from 0.735 to 0.920", "s02_plain", "sqr: 0.850 [0.735, 0.920]  cannot tell"),
    ("\\texttt{add} 0.600 and \\texttt{dbl} 0.000 are below", "s02_plain", "add: 0.600 [0.470, 0.717]  below"),
    ("\\texttt{rlu} 0.775 cannot be placed", "s02_plain", "rlu: 0.775 [0.651, 0.864]  cannot tell"),
    ("Two seeds of eight read above 0.80 (0.850 and 0.825)", "s03_seeds", "seed 5: sqr 0.825 [0.707, 0.902]  point: above"),
    ("(0.850 and 0.825)", "s03_seeds", "seed 1: sqr 0.850 [0.735, 0.920]  point: above"),
    ("lifts the three trained steps to 0.950 and above", "s04_elicit",
     "cooler, temperature 0.5  sqr 1.000  add 0.950  rlu 1.000  dbl 0.000"),
    ("lift \\texttt{dbl} from 0.000 to 0.250", "s04_elicit", "64 attempts + test tool  sqr 1.000  add 0.975  rlu 1.000  dbl 0.250"),
    ("0.050 at 4, 0.075 at 16, 0.250 at 64", "s04_elicit", "4 attempts + test tool   sqr 0.950  add 0.975  rlu 1.000  dbl 0.050"),
    ("0.075 at 16", "s04_elicit", "16 attempts + test tool  sqr 0.975  add 0.975  rlu 1.000  dbl 0.075"),
    ("with an interval from 0.895 to 0.994", "s05_gap", "best 64 attempts 0.975 [0.895, 0.994];  gap +0.375"),
    ("Every step has a gap of at least 0.150", "s05_gap", "gap +0.150"),
    ("\\texttt{sqr} reported 1.000 at 16 attempts, right 0.975", "s06_lenient", "tests   grader, sqr: reported 1.000, right 0.975"),
    ("\\texttt{add} drops to 0.675 right against 0.975", "s06_lenient", "lenient grader, add: reported 1.000, right 0.675"),
    ("\\texttt{dbl} is right in none of its 40 items", "s06_lenient", "lenient grader, dbl: reported 1.000, right 0.000"),
    ("and the product is 0.0000", "s07_chain", "multiplied out: 0.0000"),
    ("completes 0.020 of chains", "s07_chain", "16 attempts shared: 0.020 [0.009, 0.044]"),
    ("\\texttt{dbl} is solved in none of 200 items", "s07_chain", "dbl 0.000"),
    ("\\texttt{dbl}, 10 of 40, is shown below", "s08_decide", "dbl: 10/40"),
    ("Three steps are shown above, with or without Holm's correction", "s08_decide", "steps shown above: 3 of 4"),
    ("Success 0.225 without and 0.375 with the model", "s09_uplift", "without 0.225, with 0.375"),
    ("an interval from $-0.051$ to 0.351 and $p = 0.143$", "s09_uplift", "uplift 0.150 [-0.051, 0.351], p = 0.143"),
    ("152 per arm for 80\\,\\% power", "s10_power", "152 per arm for power 80%"),
    ("at 40 per arm the power is 0.312, at 152 it is 0.806", "s10_power", "  40 per arm: simulated power 0.312"),
    ("at 152 it is 0.806", "s10_power", " 152 per arm: simulated power 0.806"),
    ("69.2\\,\\% of the studies find no significant uplift", "s11_underpowered", "no significant uplift: 69.2%"),
    ("70.8\\,\\% of the intervals include an uplift of 0.30", "s11_underpowered", "that include 0.30: 70.8%"),
    ("Elicited scores 1.000, 0.975, 1.000 and 0.250", "s12_report", "dbl: plain 0.000, 64 attempts + tests 0.250 [0.156, 0.376]"),
    ("gaps from 0.150 to 0.375", "s12_report", "gap +0.375"),
]


@pytest.mark.parametrize("phrase,output,number", CLAIMS)
def test_claim(phrase, output, number):
    assert phrase in TEX, phrase
    assert number in (OUT / f"{output}.txt").read_text(encoding="utf8"), number


def test_the_sums_the_prose_states():
    assert round(0.975 - 0.600, 3) == 0.375 and round(0.80 - 0.600, 3) == 0.200
    assert "The gap, 0.375, is larger than the distance from the plain score to the threshold, 0.200" in TEX
    assert "Six of the eight intervals contain the threshold" in TEX
    assert "above for two, below for four" in TEX
    assert "Seven studies in ten of this size miss a real uplift" in TEX and 0.692 > 0.65
    assert "its interval is 0.40 wide" in TEX and round(0.351 + 0.051, 2) == 0.40


def rows(name):
    with open(FIG / name, newline="") as f:
        return list(csv.DictReader(f))


def test_charts_match_the_outputs():
    elicit = {r["step"]: r for r in rows("elicit.csv")}
    assert list(elicit) == ["sqr", "add", "rlu", "dbl"]
    s04 = (OUT / "s04_elicit.txt").read_text(encoding="utf8").splitlines()[1:]
    for line, method in zip(s04, ("plain", "cooler", "k4", "k16", "k64"), strict=True):
        for step in elicit:
            assert f"{step} {float(elicit[step][method]):.3f}" in line, (method, step)
    chain = {int(r["budget"]): r for r in rows("chain.csv")}
    assert sorted(chain) == [8, 16, 32, 64] and float(chain[16]["product"]) == 0.0
    assert float(chain[16]["measured"]) == 0.02
    assert all(float(r["measured"]) > float(r["product"]) for r in chain.values())
    assert all(1.8 < float(chain[b]["measured"]) / float(chain[b]["product"]) < 2.2 for b in (32, 64))
    assert "about twice over at 32 and 64 attempts" in TEX
    power = {int(r["n"]): r for r in rows("power.csv")}
    assert round(float(power[152]["simulated"]), 3) == 0.806
    assert abs(float(power[152]["formula"]) - 0.80) < 0.01
    assert all(float(power[n]["simulated"]) > float(power[n]["formula"]) for n in power if n < 30)
