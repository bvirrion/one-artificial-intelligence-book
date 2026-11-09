"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the number is in the output.
The steps read cached runs; their digits are the laptop's, so the checks against outputs are `reference`."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/20-project-modernise-your-gpt.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/20-project-modernise-your-gpt"

CLAIMS = [
    ("the plain model has 171\\,264 parameters and reaches 3.3558", "s01_harness",
     "parameters 171,264  val 3.3558"),
    ("124\\,352 parameters and 3.0806", "s01_harness", "parameters 124,352  val 3.0806"),
    ("so the floor for three seeds is 0.0134", "s02_noise", "floor = 2 sd / sqrt(3) = 0.0134"),
    ("standard deviation of 0.0116", "s02_noise", "null gains: mean -0.0045, sd 0.0116"),
    ("Ten seeds of the plain model spread over 0.0375, with a standard deviation of 0.0123", "s02_noise",
     "sd 0.0123, range 0.0375"),
    ("The mean null gain is $-0.0045$", "s02_noise", "mean -0.0045"),
    ("took between 31 and 46 seconds", "s02_noise", "same model and recipe: 31 to 46"),
    ("none passes it", "s02_noise", "120 triples of seeds: 0 (0.0%)"),
    ("26 of the 120 null triples, 22\\,\\%", "s11_mutants", "floor 0.0000, false accepts 26 of 120"),
    ("0.0146 against 0.0116", "s11_mutants", "same 32 windows        sd of a null gain 0.0146"),
    ("it spreads over 0.0497", "s11_mutants", "different windows      sd of a null gain 0.0497"),
    ("31 of the 120 null triples pass the floor", "s11_mutants", "accepted at floor 0.0134:  31 of 120"),
    ("a mean gain of $-0.0014$ against a floor of 0.0134", "s03_rmsnorm", "mean -0.0014   floor 0.0134"),
    ("the 33 and 40 seconds", "s03_rmsnorm", "laptop seconds a run 33 -> 40"),
    ("$+0.2490$, $+0.2446$, $+0.2449$", "s04_swiglu", "+0.2490  +0.2446  +0.2449"),
    ("with 512 parameters fewer. Kept.", "s04_swiglu", "171,264 -> 170,752"),
    ("It costs 0.18 nats, on all three seeds", "s05_tying", "-0.1735  -0.1975  -0.1741   mean -0.1817"),
    ("$+0.1092$, eight floors", "s06_rope", "mean +0.1092"),
    ("$+0.09$ to $+0.13$", "s06_rope", "+0.1317  +0.0902  +0.1058"),
    ("costs 0.0104 on the mean", "s07_gqa", "mean -0.0104"),
    ("falls from 1\\,024 to 512 bytes per token", "s07_gqa", "key-value heads 2: 512 bytes a token"),
    ("Rotary positions gain 0.17 on the plain model and 0.11 after SwiGLU", "s12_report",
     "rope      +0.1716  +0.1092"),
    ("SwiGLU gains 0.25 on the plain model and 0.18 after rotary positions", "s08_interaction",
     "swiglu   +0.1844  yes"),
    ("its cost is 0.03 on rotary positions", "s08_interaction", "on rope           -0.0315"),
    ("The three kept changes reach 2.9983; all five reach 3.0830", "s08_interaction", "mean 2.9983"),
    ("all five reach 3.0830", "s08_interaction", "3.0801   mean 3.0830"),
    ("RMSNorm on the kept set costs 0.0115", "s08_interaction", "rmsnorm  -0.0115  no"),
    ("The same digest, 89796ef168b4", "s09_modern_config", "digest 89796ef168b4   ModernGPT"),
    ("the five together remove 46\\,912", "s09_modern_config", "all five                    124,352  -46,912"),
    ("the kept set gains 0.1614 on the mean", "s10_final", "gain at 5,000 steps +0.1705  +0.1599  +0.1539   mean +0.1614"),
    ("from 0.3450 to 0.1614", "s10_final", "gain at 1,500 steps +0.3581  +0.3410  +0.3359   mean +0.3450"),
    ("$-0.0754$ & $-0.1817$ & $-33\\,792$", "s12_report", "tie       -0.0754  -0.1817  -33,792"),
    ("GQA, 2 groups & $-0.0066$ & $-0.0104$ & $-8\\,192$ & 512", "s12_report",
     "gqa       -0.0066  -0.0104   -8,192      512"),
]


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.reference
def test_charts():
    rows = list(csv.DictReader(open(FIG / "cumulative.csv")))
    assert [r["label"] for r in rows] == ["plain", "rmsnorm", "swiglu", "tie", "rope", "gqa"]
    assert [r["kept"] for r in rows] == ["1", "0", "1", "0", "1", "1"] and float(rows[-1]["kept_val"]) == 2.9983
    for r in rows:
        assert abs(float(r["tried"]) + float(r["up"]) - float(r["hi"])) < 2e-4
    counts = [int(r["count"]) for r in csv.DictReader(open(FIG / "aa.csv"))]
    assert sum(counts) == 120 and max(float(r["centre"]) for r in csv.DictReader(open(FIG / "aa.csv"))) < 0.0134


def test_derived_numbers():
    assert round(0.2462 + 0.1716 - 0.0066, 4) == 0.4112 and round(3.3433 - 2.9983, 4) == 0.3450
    assert round(0.4112 / 0.3450 - 1, 2) == 0.19  # "overstates the gain by a fifth"
    assert round(3.0830 - 2.9983 - 0.0115, 2) == 0.07 and round(3.0830 - 2.9983, 3) == 0.085
    assert round(0.2462 / 0.0134) == 18 and round(0.1092 / 0.0134) == 8 and round(0.1817 / 0.0134, 1) == 13.6
    assert round(2 * 0.0116 / 3**0.5, 4) == 0.0134 and round(0.0045 / (0.0116 / 10**0.5), 1) == 1.2
    assert round(2**0.5 * 0.0123, 3) == 0.017 and round(26 / 120 * 100) == 22
    assert round(0.1817 / 0.0315, 1) == 5.8 and 512 + 4096 + 8192 == 12_800
    assert round(33_792 / 170_752, 2) == 0.2 and round(0.1614 / 0.0070) == 23
    for phrase in ("one null change in 44", "47\\,000 parameters fewer", "12\\,800 parameters fewer", "six times that on SwiGLU",
                   "the sum overstates the gain by a fifth", "accounts for the other 0.07", "0.085 worse"):
        assert phrase in TEX, phrase
