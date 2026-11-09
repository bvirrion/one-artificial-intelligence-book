"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/classical-ml/{HERE.name}.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("The inertia falls from 2\\,952 to 576", "s01_lloyd", "[2952.3, 1017.6, 579.6, 575.8, 575.7]"),
    ("1\\,561 iterations, and not one raised the inertia", "s02_never_rises", "200 runs, 1561 iterations"),
    ("Start 0 converges in six iterations to an inertia of 1\\,065", "s03_bad_start",
     "start 0: converged in 6 iterations, inertia 1065.2"),
    ("Start 6 converges to 582", "s03_bad_start", "start 6: converged in 7 iterations, inertia 582.4"),
    ("The left centre sits at $x = 2.0$", "s03_bad_start", "centres at x = [2.0, 13.6, 15.5, 18.1]"),
    ("mean inertia of 1\\,361 against 4\\,901", "s04_kmeanspp", "4901.3"),
    ("76 percent of its runs reach the best inertia, against 38 percent", "s04_kmeanspp",
     "k-means++                        1360.5                701.4   1086.9       0.76"),
    ("The worst run is the same, 1\\,087, for both", "s04_kmeanspp", "888.1   1086.9       0.38"),
    ("only the bound of 20 iterations ends it", "s05_empty", "iterations run: 20 of the limit of 20"),
    ("one cluster of 300 points", "s05_empty", "points per cluster: [0, 300, 0, 0]"),
    ("hold 103, 92, 45 and 60 points, and the inertia is 484", "s05_empty",
     "points per cluster [103, 92, 45, 60], inertia 484.0"),
    ("0.27 on the moons, 0.66 on the stretched groups, 0.04 on the unequal sizes and 0.64 in mixed units",
     "s06_gallery", "mixed units    k = 3: inertia  198390886.2, agreement with the planted groups (ARI) 0.64"),
    ("The second and third centres each remove more than 1\\,200; the fourth removes 92", "s07_elbow",
     " 4     484.0       91.6"),
    ("The highest score, 0.63, is at $k = 3$", "s08_silhouette", " 3  0.6314   0.6314"),
    ("its highest value, 0.402, is at $k = 6$", "s09_noise", " 6     404.9   0.402"),
    ("between 0.36 and 0.40 for every $k$", "s09_noise", " 2    1471.8   0.359"),
    ("Complete linkage finds the groups, with an ARI of 0.89", "s10_agglomerative",
     "cluster sizes [103, 91, 106], ARI 0.89"),
    ("Single linkage returns two clusters of one point and one of 298", "s10_agglomerative",
     "cluster sizes [1, 1, 298], ARI 0.00"),
    ("at heights 1.87 and 1.92", "s10_agglomerative", "[1.87, 1.92]"),
    ("On the bridge, single linkage scores 0.00: one stray point, and 211 points in one cluster", "s11_bridge",
     "cluster sizes [1, 211]"),
    ("single linkage is perfect and the others are not", "s11_bridge", "two moons      1.00      0.43      0.26"),
    ("ARI 0.67. Seven clusters are at least 85 percent one digit", "s12_digits",
     "ARI against the true digits 0.67"),
    ("one cluster of 256 is barely half nines", "s12_digits", "    4    256            9             0.55"),
    ("only 90 ones form a cluster of their own, at 61 percent", "s12_digits", "    1     90            1             0.61"),
    ("The same inertia to four decimals, 575.6560", "s13_library", "ours 575.6560, scikit-learn 575.6560"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_digit_shares():
    lines = (OUT / "s12_digits.txt").read_text(encoding="utf8").splitlines()[3:]
    shares = [float(line.split()[-1]) for line in lines]
    assert sum(s >= 0.85 for s in shares) == 7


def test_elbow_drops():
    rows = [line.split() for line in (OUT / "s07_elbow.txt").read_text(encoding="utf8").splitlines()[2:]]
    drops = {int(r[0]): float(r[2]) for r in rows if len(r) == 3}
    assert drops[2] > 1200 and drops[3] > 1200 and round(drops[4]) == 92
