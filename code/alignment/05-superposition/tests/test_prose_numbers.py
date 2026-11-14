"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/05-superposition.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/05-superposition"

CLAIMS = [
    ("keeps twelve of them; at one time in a hundred, nineteen", "s05_sparse", "0.900      12"),
    ("keeps twelve of them; at one time in a hundred, nineteen", "s05_sparse", "0.990      19"),
    ("a toy model of 120 parameters", "s02_model", "120 parameters"),
    ("two at a time on average, and no feature at all in 0.120", "s01_features",
     "mean 2.00, none on in 0.120"),
    ("The norms are scattered between 0.15 and 0.80; six of them pass 0.5", "s03_uniform",
     "features with norm above 0.5: 6"),
    ("The loss of the last batch, 1.245", "s03_uniform", "loss 1.245"),
    ("columns of norm 1.00, 1.00, 1.00, 1.00 and 0.99; the rest, 0.17 and less", "s04_dense",
     "1.00 1.00 1.00 1.00 0.99 0.17 0.05"),
    ("against the 0.390 printed", "s04_dense", "loss 0.390"),
    ("PCA's top five directions are the same five features", "s04_dense", "[0, 1, 2, 3, 4]"),
    ("ten at 0.7, twelve at 0.9, sixteen at 0.97", "s05_sparse", "0.970      16"),
    ("Features 0 and 11 sit at $-1.00$ from each other", "s06_gram",
     " 0  1.02 -0.00 -0.00  0.00  0.00  0.00  0.00 -0.00 -0.00 -0.00 -0.00 -1.00"),
    ("Their biases are $-0.14$ to $-0.17$", "s06_gram",
     "biases of features 0-11: 0.00 -0.16 -0.16 -0.17 -0.16 -0.16 -0.15 -0.15 -0.15 -0.15 -0.14 0.00"),
    ("by up to 0.79 in absolute value", "s06_gram", " 1 -0.00  1.20 -0.79"),
    ("at 0.99, all five at 72 degrees", "s07_geometry",
     "5 stored (in 8 of 8 starts), loss 0.0005, gaps (degrees): 72 72 72 72 73"),
    ("At sparsity 0.5, four features at right angles", "s07_geometry",
     "4 stored (in 2 of 8 starts), loss 0.2609, gaps (degrees): 90 90 90 90"),
    ("an antipodal pair, $W = (-1, 1)$", "s07_geometry", "W = -1.00  1.00 (in 2 of 8 starts)"),
    ("only two of eight reach the antipodal pair", "s07_geometry", "W = -0.97  0.97 (in 2 of 8 starts)"),
    ("The sum of the dimensionalities is 5.00 or 4.99", "s08_dimensionality", "0.97      20      4.99"),
    ("eight of the nine stored features have $D_i = 0.50$", "s08_dimensionality",
     "0.50       9      5.00   0.74 0.50 0.50 0.50 0.50 0.50 0.50 0.50 0.50"),
    ("have $D_i$ between 0.51 and 0.74", "s08_dimensionality", "0.74 0.71 0.57 0.57 0.51"),
    ("superposition appears between importances 0.56 and 1.78", "s09_phase",
     "0.50 |                      -     -     -   sup   sup   sup  only  only  only"),
    ("at 0.1 and below, everywhere on the grid", "s09_phase",
     "0.10 |                    sup   sup   sup   sup   sup   sup   sup   sup   sup"),
    ("dropped if it is less important than feature~0 and stored alone if more", "s09_phase",
     "1.00 |                      -     -     -     -   sup  only  only  only  only"),
    ("With the ReLU, 5, 12, 19 and 20 features stored; without it, five", "s10_linear",
     "ReLU on : features stored at sparsity 0.000: 5, 0.900: 12, 0.990: 19, 0.999: 20"),
    ("32\\,768 positions in all", "s11_neurons", "32768 contexts, 512 neurons"),
    ("``time-limited de\\ldots'' and ``night-index de\\ldots''", "s11_neurons",
     "4.57  'ime-limited de' ['p']"),
    ("The third context, an \\texttt{er} after \\texttt{div}", "s11_neurons",
     "3.77  'nds were being div' ['er']"),
    ("for the second digit of 21 and of 11", "s12_top20", "' chapters 9 to 1' ['1']"),
    ("A median of 8 distinct tokens; one token only for 3 neurons of 512, ten or more for 124",
     "s13_count", "median 8, 1 for 3 of 512 neurons, 10 or more for 124"),
    ("176 neurons draw their top twenty from all six domains, and only 2 from one", "s13_count",
     "1: 2 2: 11 3: 24 4: 104 5: 195 6: 176"),
    ("Twenty random contexts cover all six domains for 292 neurons", "s13_count",
     "1: 0 2: 0 3: 2 4: 35 5: 183 6: 292"),
    ("changes by at most $7 \\times 10^{-7}$", "s14_basis", "largest change of output 7.2e-07"),
    ("BASE's held-out loss goes from 2.522 to 5.961", "s14_basis", "BASE, held-out loss: 2.522"),
    ("BASE's held-out loss goes from 2.522 to 5.961", "s14_basis", "block 2's neurons rotated: 5.961"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_arithmetic_the_prose_does():
    assert round(sum(0.9**i for i in range(5, 20)) / 12, 3) == 0.391 and "= 0.391$" in TEX
    assert 15 / 12 == 1.25 and "$15/12 = 1.25$" in TEX
    assert 1 / 0.9**19 > 7 and "more than seven times" in TEX
    assert round(0.1 * 0.1, 2) == 0.01 and "once in a hundred samples" in TEX
    import math
    assert round(math.cos(math.radians(72)), 2) == 0.31 and round(math.cos(math.radians(144)), 2) == -0.81
    assert 35 + 2 == 37 and 104 + 24 + 11 + 2 == 141 and "four or fewer for 141" in TEX
    assert 5.961 / 2.522 > 2 and "more than doubles the loss" in TEX
    assert 5 + 5 + 3 == 13  # contexts of s12: five de[p], two pro[p], one felds[p] ... counted by hand


def test_the_figures_carry_the_printed_numbers():
    norms = [r.split(",") for r in (FIG / "norms.csv").read_text().splitlines()[1:]]
    stored = [sum(float(r[2]) > 0.5 for r in norms if r[1] == str(k)) for k in range(6)]
    assert stored == [5, 10, 12, 16, 19, 19]
    kinds = [r.split(",") for r in (FIG / "phase.csv").read_text().splitlines()[1:]]
    printed = (OUT / "s09_phase.txt").read_text().splitlines()[2:9]
    names = {"-": "0", "only": "1", "sup": "2"}
    for d, line in enumerate(printed):
        cells = line.split("|")[1].split()
        assert [names[c] for c in cells] == [r[2] for r in kinds if r[1] == str(d)]
    distinct = {int(r.split(",")[0]): int(r.split(",")[1])
                for r in (FIG / "distinct.csv").read_text().splitlines()[1:]}
    assert distinct[1] == 3 and sum(v for k, v in distinct.items() if k >= 10) == 124
    assert sum(distinct.values()) == 512
