"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("a radius of gyration of 10.0\\,\\AA", "s01_chain", "radius of gyration 10.0 A"),
    ("Of its 349 pairs in contact, 151 are at least 6 apart in the chain and 98 at least 12",
     "s01_chain", "all : 349 pairs in contact, at least 6 apart : 151 pairs in contact, at "
     "least 12 apart: 98"),
    ("two of them share 12\\,\\% of their letters", "s02_potts",
     "two sequences share 12% of their letters"),
    ("between 5.0 and 7.8\\,\\AA{} apart", "s03_mi", "residues 46 and 61: MI 0.220, 5.0 A"),
    ("for this family and for each of 20", "s03_mi",
     "family 2000: precision at L/5 1.00 20 families: mean precision at L/5 1.00"),
    ("falls from 1.00 to 0.46", "s04_apc", "down a tree : MI 0.46, MI with APC 0.82"),
    ("back to 0.82", "s04_apc", "MI with APC 0.82"),
    ("count as 965 effective ones", "s04_apc", "effective sequences 965 of 1,000"),
    ("0.93 against 0.82 over five families", "s05_plm",
     "mean of 5 at L/5: MI with APC 0.82, pseudolikelihood 0.93"),
    ("they find 60\\,\\% contacts against 48\\,\\%", "s05_plm",
     "mean of 5 at L : MI with APC 0.48, pseudolikelihood 0.60"),
    ("0.87 against 0.85", "s06_attention", "depth 1,000: at L/5 APC 0.85, model 0.87"),
    ("finds 52\\,\\% contacts among its top 12 against 44\\,\\%", "s06_attention",
     "depth 300: at L/5 APC 0.44, model 0.52"),
    ("at 30 it finds 18\\,\\% against 9\\,\\%", "s06_attention",
     "depth 30: at L/5 APC 0.09, model 0.18"),
    ("a median RMSD of 11.5\\,\\AA", "s07_coords",
     "from line: median RMSD 11.5 A, with a mirror allowed 11.1 A"),
    ("10.1\\,\\AA, and 8.5 when a mirror is allowed. In 23 of the 50", "s07_coords",
     "from mds : median RMSD 10.1 A, with a mirror allowed 8.5 A; mirror images 23 of 50"),
    ("44 against 45 at the median", "s08_lddt", "median lDDT 44 the others : 27 families"),
    ("calls the mirror images 2\\,\\AA{} worse", "s08_lddt", "median RMSD 10.9 A"),
    ("an RMSD of 7.9\\,\\AA{} and a perfect lDDT of 100", "s08_lddt",
     "the true structure's own mirror: RMSD 7.9 A, lDDT 100"),
    ("is 0.09, and its mean error is 12.5 points", "s09_confidence",
     "mean |pLDDT - lDDT| 12.5; correlation 0.09"),
    ("47.6 against 43.5", "s09_confidence", "70- 90 117 74.1 47.6"),
    ("from a mean lDDT of 44 to 38, and the head's confidence rises, from 46 to 54",
     "s10_shallow", "depth 30: mean pLDDT 54.4, mean lDDT 38.4"),
    ("from 2\\,\\% to 21\\,\\%", "s10_shallow", "confident and wrong 21.2%"),
    ("mean pLDDT of 46, and the predictions score 44", "s10_shallow",
     "depth 1,000: mean pLDDT 46.1, mean lDDT 44.0; confident and wrong 2.0%"),
    ("the model finds 78\\,\\% contacts among its top 12", "s11_split",
     "split random: test families seen in training 100%; precision at L/5 0.78"),
    ("it finds 32\\,\\%. Same model", "s11_split",
     "split family: test families seen in training 0%; precision at L/5 0.32"),
]


def output(step):
    return " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data():
    depth = {int(r["depth"]): (float(r["apc"]), float(r["model"])) for r in table("depth.csv")}
    assert set(depth) == {30, 100, 300, 1000}
    assert all(m >= a for a, m in depth.values())
    rel = table("reliability.csv")
    assert {int(r["depth"]) for r in rel} == {30, 1000}
    assert all(int(r["residues"]) >= 20 for r in rel)
    assert (FIG / "maps.png").exists()
    assert round(10.9 - 8.7) == 2                         # the mirror images, 2 A worse
    assert round(100 * (0.78 - 0.32)) == 46 and "the 46 points" in TEX
