"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (s03, s06) are checked for what does not depend on the machine only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/22-on-device-inference.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/22-on-device-inference"

CLAIMS = [
    ("with 5\\,MiB the model loads and runs in 4.4\\,MiB", "s01_limit", "limit  5 MiB: loaded, 16 tokens; anonymous 4.4"),
    ("with 4\\,MiB the allocation fails", "s01_limit", "limit  4 MiB: std::bad_alloc"),
    ("For BASE the prediction is 4.10\\,MiB", "s02_budget", "4.10 MiB"),
    ("needs 12.48\\,GiB for its weights", "s02_budget", "12.48 GiB"),
    ("at 4 bits its weights are 3.12\\,GiB", "s02_budget", "3.12 GiB         2.00 GiB      5.12 GiB"),
    ("worse than SMALL at 8 bits", "s04_bits", "budget   400 KiB: small at 8 bits"),
    ("2.872 against 3.063", "s04_bits", "base      3    394,368  3.063"),
    ("the full cache in 16 bits allows 778 tokens", "s05_context", "778"),
    ("a quarter of the heads in 8 bits allows 6\\,227", "s05_context", "6,227"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_measured_structure():
    """Counts, orders and the memory split, never the digits of a time."""
    rows = [line.split() for line in (OUT / "s03_map.txt").read_text(encoding="utf8").splitlines()[3:]]
    assert len(rows) == 8
    wide = {(r[1], r[2]): [float(x) for x in r[3:]] for r in rows if r[0] == "width512"}
    assert wide[("read", "warm")][3] > 50 and wide[("map", "warm")][3] < 1 and wide[("map", "warm")][6] > 50
    assert wide[("map", "warm")][0] < 1 < wide[("read", "warm")][0]
    assert wide[("map", "cold")][1] > wide[("map", "warm")][1] and wide[("read", "cold")][0] > wide[("read", "warm")][0]
    assert "54.6\\,MiB" in TEX and round(wide[("map", "warm")][5] + wide[("map", "warm")][6], 1) == 54.6
    lines = (OUT / "s06_sustained.txt").read_text(encoding="utf8").splitlines()
    assert len(lines) == 16 and lines[-1].startswith("thermal zones 0") and "no thermal zone" in TEX


def test_figure_data():
    bits = list(csv.DictReader((FIG / "bits.csv").open()))
    assert len(bits) == 12 and {r["tier"] for r in bits} == {"base", "small"}
    load = {r["case"]: r for r in csv.DictReader((FIG / "measured_load.csv").open())}
    assert set(load) == {"read warm", "read cold", "map warm", "map cold"}
    assert float(load["map warm"]["load"]) < 1 < float(load["read warm"]["load"])
    assert len(list(csv.DictReader((FIG / "measured_sustained.csv").open()))) == 12


def test_derived_numbers():
    assert round(942_848 * 4 / 2**20, 2) == 3.60 and "3.6\\,MiB" in TEX
    assert round(2.00 / 5.12, 2) == 0.39 and "two fifths of it keys and values" in TEX
    assert round(2.00 / 3.12, 2) == 0.64 and "two thirds of the weights" in TEX
    assert round(3.063 - 2.427, 2) == 0.64 and round(2.516 - 2.427, 3) == 0.089 and round(511_616 / 1024) == 500
    assert round(942_848 / 171_264, 1) == 5.5 and 6227 // 778 == 8
    assert 4 - 6.7e9 * 4 / 8 / 2**30 - 0.5 == pytest.approx(0.38, abs=0.01)
