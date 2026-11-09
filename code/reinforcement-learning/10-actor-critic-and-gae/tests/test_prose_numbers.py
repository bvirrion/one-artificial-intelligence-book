"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("falls from 0.093 at $\\lambda = 0$ to exactly 0", "s03_exact", "  0.00   0.0932"),
    ("grows from 1.9 to 10.6", "s03_exact", "1.878"),
    ("grows from 1.9 to 10.6", "s03_exact", "10.602"),
    ("447 to 482 moves in the last block", "s01_a2c", "476.8   476.5   481.7   447.2   473.8"),
    ("9.3 to 9.5 moves in the last block", "s02_mask", "9.4     9.4     9.4     9.5     9.3"),
    ("an area of 175 to 209 against 262 to 291", "s05_gae_a2c", "209.2   174.7   198.6   207.3   195.9"),
    ("an area of 175 to 209 against 262 to 291", "s05_gae_a2c", "278.3   291.1   285.5   262.3   272.7"),
    ("99.4 to 99.8 when the cut is handled, 86.2 to 86.4", "s06_cut", "99.4   99.5   99.6   99.7   99.7   99.7   99.8"),
    ("99.4 to 99.8 when the cut is handled, 86.2 to 86.4", "s06_cut", "86.2   86.3   86.3   86.3   86.3   86.4   86.4"),
    ("areas, 253 to 291, and last blocks, 424 to 477", "s06_cut", "291.3   273.9   276.8   253.4   280.6"),
    ("areas, 253 to 291, and last blocks, 424 to 477", "s06_cut", "436.6   476.7   468.4   424.2   463.3"),
    ("overlap the right version's", "s05_gae_a2c", "484.6   460.0   456.3   424.9   480.0"),
    ("the falling move is worth 90.10 instead of 1", "s04_gae", "1.6587"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8")


def test_lambda_sweep_claims():
    rows = {float(r["lambda"]): {k: float(x) for k, x in r.items()} for r in csv.DictReader((FIG / "lambda.csv").open())}
    assert "its interval of 183 to 209 clear of theirs" in TEX
    assert (round(rows[0.0]["area_lo"]), round(rows[0.0]["area_hi"])) == (183, 209)
    assert all(rows[0.0]["area_hi"] < rows[lam]["area_lo"] for lam in (0.8, 0.9, 0.95, 1.0))
    high = [rows[lam] for lam in (0.8, 0.9, 0.95, 1.0)]
    assert max(r["area_lo"] for r in high) < min(r["area_hi"] for r in high)  # all four overlap
    assert "from 140.5 to 236.8, and lies below 0.9, 0.95 and 1" in TEX
    assert (rows[0.5]["area_lo"], rows[0.5]["area_hi"]) == (140.5, 236.8)
    assert all(rows[0.5]["area_hi"] < rows[lam]["area_lo"] for lam in (0.9, 0.95, 1.0))
    assert rows[0.5]["area_hi"] > rows[0.8]["area_lo"]
    assert "all six end between 402 and 497 moves" in TEX
    assert round(min(r["last_lo"] for r in rows.values())) == 402
    assert round(max(r["last_hi"] for r in rows.values())) == 497
    assert max(r["last_lo"] for r in rows.values()) < min(r["last_hi"] for r in rows.values())


def test_weight_caption():
    assert "after 1.4, 8.7 and 16.3 steps" in TEX and "gives 2.0, 9.2 and 16.8" in TEX
    for lam, exact, rule in ((0.5, 1.4, 2.0), (0.9, 8.7, 9.2), (0.95, 16.3, 16.8)):
        x = 0.99 * lam
        assert round(-1 / math.log(x), 1) == exact and round(1 / (1 - x), 1) == rule
