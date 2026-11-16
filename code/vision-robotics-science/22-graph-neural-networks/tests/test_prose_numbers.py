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
    ("of which 769 have no ring, 722 one and 509 two; a gap of mean 0.508, from 0 to 2.236",
     "s01_graphs", "no ring 769, one 722, two 509 Hueckel gap: mean 0.508, from 0.000 to 2.236"),
    ("The MLP's error on the molecules as generated, 0.249, beats the mean by a little. Renumber "
     "their atoms and it is 0.329", "s02_mlp",
     "test error, atoms as generated: 0.249; renumbered: 0.329; always the mean: 0.297"),
    ("differ by 0.33 on average and by 1.61 at worst", "s02_mlp",
     "answers differ by 0.330 on average, at most 1.610"),
    ("three layers reach a test error of 0.132 against the MLP's 0.249", "s03_message",
     "trained, test error 0.132; renumbered 0.132; largest change 3.3e-07"),
    ("weights are $1/\\sqrt{3 \\times 4} = 0.289$ and $1/\\sqrt{3 \\times 3} = 0.333$", "s04_gcn",
     "from 0, weight 0.289 from 2, weight 0.289 from 1, weight 0.333"),
    ("three GCN layers do a little worse than three of", "s04_gcn",
     "three GCN layers, test error 0.147"),
    ("The right answer goes from 43.3 to 83.1\\,\\%, from the same 60 labels", "s05_nodes",
     "MLP: accuracy on the 540 unlabelled nodes 43.3% GCN: accuracy on the 540 unlabelled nodes 83.1%"),
    ("A bag of atoms already does better than the MLP, 0.228 against 0.249", "s06_depth",
     "bag of atoms: test error 0.228"),
    ("to 0.146 at four", "s06_depth", "4 rounds : test error 0.146"),
    ("$-0.8773$, $-0.5591$, $-0.7383$ and $1.6323$", "s07_wl",
     "the network's four outputs: -0.8773 -0.5591 -0.7383 1.6323 Weisfeiler-Lehman colour counts "
     "equal after 3 rounds: True"),
    ("The sum: 100\\,\\% right, six different outputs for the six stars; the mean and the "
     "maximum: 50\\,\\%, one output for all six", "s08_aggregate",
     "mean: accuracy 50%; distinct outputs for the six stars: 1"),
    ("Plain GCNs of 8 and 32 layers are right for 32.4 and 32.6\\,\\% of the nodes", "s09_smoothing",
     "plain GCN, 8 layers: accuracy 32.4% plain GCN, 32 layers: accuracy 32.6%"),
    ("the same depths reach 95.7 and 96.9\\,\\%", "s09_smoothing",
     "residual GCN, 8 layers: accuracy 95.7% residual GCN, 32 layers: accuracy 96.9%"),
    ("the nearest class mean goes from 48.0\\,\\% to 98.7\\,\\% after 8 rounds", "s09_smoothing",
     "P^8 x: left outside the top eigenvector 0.1003, nearest class mean 98.7%"),
    ("by 64 rounds only 0.0002 of the features is left", "s09_smoothing",
     "P^64 x: left outside the top eigenvector 0.0002, nearest class mean 36.7%"),
    ("Depth 2, 4 leaves: 100.0\\,\\% right, chance 25.0\\,\\%; depth 3, 8 leaves: 32.6\\,\\% "
     "against 12.5", "s10_squashing", "depth 3, 8 leaves: accuracy 32.6%, chance 12.5%"),
    ("full batch would need about 2.8\\,GB", "s11_large",
     "full batch needs about 2.8 GB for its messages alone over the cap of 1.5 GB"),
    ("each batch of 128 labelled nodes needs at most 2\\,394 nodes", "s11_large",
     "at most 2,394 nodes in a batch accuracy on 2,000 unlabelled nodes 70.5%"),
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
    rows = {int(r["k"]): r for r in table("smoothing.csv")}
    assert len(rows) == 65 and float(rows[16]["outside"]) == float(rows[16]["predicted"])
    rate = (float(rows[64]["outside"]) / float(rows[16]["outside"])) ** (1 / 48)
    assert round(rate, 2) == 0.90
    assert "falls by a factor of about 0.9 per round" in TEX
    assert "the second largest eigenvalue of $\\hat A$ for this graph is 0.899" in TEX
    for k, acc in ((0, 0.48), (8, 0.987), (64, 0.367)):
        assert float(rows[k]["accuracy"]) == acc
    squash = [(int(r["depth"]), float(r["accuracy"])) for r in table("squashing.csv")]
    assert squash == [(2, 1.0), (3, 0.326), (4, 0.125)]
