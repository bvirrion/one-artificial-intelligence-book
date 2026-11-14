"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/07-transcoders-and-attribution-graphs.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/07-transcoders-and-attribution-graphs"

CLAIMS = [
    ("120 people, each born in one of 20 towns, each town on one of 10 rivers", "s01_world",
     "120 people, 20 towns, 10 rivers"),
    ("Tetun, born in Nemis on the Tetel, is one of the 30", "s01_world",
     "held out of the two-hop sentences: 30 people, Tetun among them"),
    ("Everything is at chance until step 200", "s02_train",
     " 200  1.142  0.14   0.10          0.11              0.10"),
    ("the seen two-hop questions (1.00) and the held-out ones (0.97)", "s02_train",
     " 300  0.926  0.96   1.00          1.00              0.97"),
    ("from step 400, all four are 1.00", "s02_train",
     " 400  0.850  1.00   1.00          1.00              1.00"),
    ("both kinds of two-hop question are at chance, 0.10", "s03_no_two_hop", "two-held   0.10"),
    ("the loss moves from 0.821 to 0.822; with both mean-ablated, to 3.432", "s04_transcoders",
     "loss: clean 0.821, both layers replaced 0.822, both mean-ablated 3.432"),
    ("both transcoders together keep 0.9997 of the loss", "s04_transcoders",
     "loss recovered 0.9997"),
    ("A fifth of the features of each never fire", "s04_transcoders", "dead 0.195"),
    ("Right on 90 of 90 seen and 30 of 30 held-out questions", "s05_replace",
     "held out: replacement model right on 30 of 30"),
    ("153 nodes: 8 embeddings, 128 features", "s06_graph",
     "{'embed': 8, 'feature': 128, 'error': 16, 'logit': 1}"),
    ("The 3\\,245 nonzero edges", "s06_graph", "edges with a nonzero weight: 3245"),
    ("The edges into the answer, 8.9301, plus the constant from biases, $-0.6751$, give 8.2550",
     "s06_graph", "8.9301 + constant -0.6751 = 8.2550"),
    ("Tetun's embedding first, at 0.462", "s07_influence",
     "embed           'Tetun'        0.462       0.92"),
    ("Error nodes carry 0.116 of the influence", "s07_influence",
     "error nodes' share of the influence: 0.116"),
    ("with an influence of 0.079, at the layer and position", "s07_influence",
     "error 1         'is'           0.079"),
    ("Six of 128 features carry 0.81 of the influence", "s08_prune",
     "features: 128 in the graph, 6 kept, with 0.81 of their influence"),
    ("Feature 0.127 reads Tetun's embedding (+0.36)", "s08_prune",
     "f0.127@7     <- 'Tetun' +0.36"),
    ("writes the answer (+1.80) and feature 1.113 (+0.18)", "s08_prune",
     "f1.113@7     <- f0.127@7 +0.18"),
    ("it fires for all twelve people whose answer is Tetel", "s09_read",
     "{'Tetel': 12, 'Neper': 2, 'Mimor': 11}"),
    ("Feature 1.113 is on for four towns on three rivers", "s09_read",
     "rivers of those towns: ['Peno', 'Riro', 'Tetel']"),
    ("a cosine of 0.25 with their birthplace's and $-0.05$ with the other towns'", "s10_embedding",
     "held out: cosine to own birthplace 0.25, to the other towns -0.05; nearest town is the "
     "birthplace for 17 of 30"),
    ("Tetun's nearest towns are Nemis, 0.29, then Nomi, 0.23", "s10_embedding",
     "[('Nemis', 0.29), ('Nomi', 0.23)"),
    ("lowers the answer's logit from 8.26 to 7.19, while the graph predicts $-2.75$",
     "s11_intervene", "answer logit 8.26 -> 7.19 (graph predicts -2.75); top word Tetel"),
    ("by 0.071 on average and by up to 3.27 nats", "s12_frozen",
     "nothing                                  0.071       3.27              9"),
    ("freezing the norms cuts the mean gap to 0.014", "s12_frozen",
     "norms                                    0.014       0.59              0"),
    ("what remains, 0.012 on average", "s12_frozen",
     "both                                     0.012       0.54              0"),
    ("9 of those above a quarter of a nat had the wrong sign", "s12_frozen",
     "1005 features turned off"),
    ("FVU from 0.079 in block~0 to 0.034 in block~3, with 0.126 of block~3's features dead",
     "s13_base", "block 3: FVU 0.034  dead 0.126"),
    ("the held-out loss rises from 2.463 to 2.653: 0.957 of the loss recovered", "s13_base",
     "loss: clean 2.463, all four replaced 2.653, all four mean-ablated 6.870; recovered 0.957"),
    ("has 691 nodes, keeps 49 features for 0.8 of the influence, and has an error share of 0.088",
     "s13_base", "691 nodes, 49 features kept for 0.8 of the influence"),
    ("has 691 nodes, keeps 49 features for 0.8 of the influence, and has an error share of 0.088",
     "s13_base", "error nodes' share of the influence: 0.088"),
    ("removing it costs 6.23 nats where the graph says 7.08", "s13_base",
     "most influential feature, 0.734 at position 9, turned off: logit of 'ter' -7.08 predicted, "
     "-6.23 measured"),
    ("World model: error share 0.07 (0.04 to 0.17), 6 features kept (up to 9)", "s14_error_share",
     "world model  error share: median 0.07, from 0.04 to 0.17; features kept for 0.8: median 6, "
     "up to 9"),
    ("BASE: error share 0.10 (0.08 to 0.16), 53 features kept (up to 138)", "s14_error_share",
     "BASE         error share: median 0.10, from 0.08 to 0.16; features kept for 0.8: median 53, "
     "up to 138"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_arithmetic_the_prose_does():
    assert round(8.9301 - 0.6751, 4) == 8.2550
    assert round(2.75 / (8.26 - 7.19), 1) == 2.6 and "by a factor of 2.6" in TEX
    assert round(0.079 / 0.116, 2) == 0.68 and "two-thirds of it is in one node" in TEX
    swaps = (OUT / "s11_intervene.txt").read_text().splitlines()[3:]
    answered = [line.split("(")[2].split(")")[0].strip() == line.split("answers ")[1].strip()
                for line in swaps]
    assert len(answered) == 10 and all(answered) and "ten times in ten" in TEX



def test_the_figures_carry_the_printed_numbers():
    rows = [r.split(",") for r in (FIG / "scatter.csv").read_text().splitlines()[1:]]
    assert len(rows) == 1005 and "The 1\\,005 single-feature interventions" in TEX
    pred, meas, held = ([float(r[i]) for r in rows] for i in range(3))
    big = [i for i, v in enumerate(pred) if abs(v) > 1]
    assert len(big) == 32 and all(abs(meas[i]) < abs(pred[i]) for i in big)
    assert "all 32 predictions larger than one nat are measured smaller" in TEX
    gap = sum(abs(m - p) for m, p in zip(meas, pred, strict=True)) / 1005
    assert round(gap, 3) == 0.071
    assert round(sum(abs(h - p) for h, p in zip(held, pred, strict=True)) / 1005, 3) == 0.014
    assert -5.8 < min(pred) and max(pred) < 0.8 and min(meas) > -5.8 and max(meas) < 0.8
    g = [r.split(",") for r in (FIG / "graphs.csv").read_text().splitlines()[1:]]
    shares = [float(r[1]) for r in g] + [float(r[3]) for r in g]
    assert 0.04 <= min(shares) and max(shares) <= 0.17
    assert sorted(int(r[2]) for r in g)[::9] == [5, 9] and sorted(int(r[4]) for r in g)[::9] == [43, 138]
    assert "BASE's need 43 to 138 features" in TEX and "the world model's 5 to 9" in TEX
    base = sorted(int(r[4]) for r in g)
    world = sorted(int(r[2]) for r in g)
    assert (world[4], base[4]) == (6, 53) and "the features a graph needs go from 6 to 53" in TEX
