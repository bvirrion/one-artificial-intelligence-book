"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/04-pruning-and-sparsity.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("About 8\\,\\% of the 937\\,984 weights are below a tenth", "s01_histogram", "937,984 weights in matrices"),
    ("only 2.7\\,\\% of its weights are that small", "s01_histogram", "head            67,584      0.0834"),
    ("0.026 nats at 30\\,\\%", "s02_prune_once", "30%  30.0%  2.4525"),
    ("At 50\\,\\% the loss rises by 0.39", "s02_prune_once", "50%  50.0%  2.8153"),
    ("at 70\\,\\% it is 4.23", "s02_prune_once", "70%  70.0%  4.2256"),
    ("2.815 falls to 2.528, against 2.427 unpruned", "s04_finetune", "after 300 steps: zeros 50.0%, loss 2.5283"),
    ("97.5\\,\\% of the weights are non-zero", "s05_mask_lost", "after 300 steps: zeros 2.5%, loss 2.5035"),
    ("5.77 against 6.09", "s06_layerwise", "90%  5.7669  6.0881"),
    ("better by 0.01 and 0.04", "s06_layerwise", "70%  4.2256  4.1874"),
    ("takes 96\\,\\% of the position table and 87\\,\\% of the head", "s06_layerwise", "position 96%"),
    ("takes 96\\,\\% of the position table and 87\\,\\% of the head", "s06_layerwise", "head 87%"),
    ("takes away 131\\,584 parameters, 14\\,\\% of the model, and costs 0.44 nats", "s07_structured",
     "25%     384     811,264  2.8654"),
    ("$4\\,096 \\times 384$, for 32 windows of 128 positions, against $512\\times128$", "s08_forgot_resize",
     "(4096x384 and 512x128)"),
    ("removing head 3 of block 0 costs 0.56 nats", "s09_heads", "block 0: +0.0449  +0.4067  +0.0940  +0.5564"),
    ("Two heads of block 0 cost 0.41 and 0.56 nats", "s09_heads", "+0.4067"),
    ("Removing heads 0 and 1 of block 1 together costs 0.005", "s09_heads",
     "the 2 least useful removed together: +0.0048"),
    ("the 8 least useful cost 0.087 together against 0.059 summed", "s09_heads",
     "the 8 least useful removed together: +0.0868 (sum of their single costs +0.0591)"),
    ("where the model's loss is 6.67", "s12_crossover", "99%  6.6660"),
    ("a model of 47\\,456 parameters", "s13_ticket", "80% of matrix weights pruned, 600 steps each"),
    ("from 2.4267 to 2.4519", "s14_same_training", "unpruned, after the same 300 steps: loss 2.4519"),
    ("0.0764 with seed 5, 0.0772 with seed 6", "s15_two_seeds", "2.5217                2.4445     +0.0772"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_claims_from_several_rows():
    """Numbers the prose derives from two or more printed values."""
    assert round(2.4525 - 2.4267, 3) == 0.026 and round(2.8153 - 2.4267, 2) == 0.39
    assert round((2.8153 - 2.5283) / (2.8153 - 2.4267), 2) == 0.74  # three quarters won back
    assert round(2.5283 - 2.4519, 4) == 0.0764 and round(2.4519 - 2.4267, 3) == 0.025
    assert round(2.8046 - 2.8153, 2) == -0.01 and round(4.1874 - 4.2256, 2) == -0.04
    assert round(942_848 - 811_264) == 131_584 and round(131_584 / 942_848, 2) == 0.14
    assert round(2.8654 - 2.4267, 2) == 0.44 and int(0.3 * 937_984) == 281_395
    ticket = {1: (4.1235, 4.1682, 3.7308), 2: (4.2393, 4.2652, 3.7167), 3: (4.2059, 4.2673, 3.7241)}
    gaps = [random - rewound for rewound, random, _ in ticket.values()]
    assert all(g > 0 for g in gaps) and round(min(gaps), 2) == 0.03 and round(max(gaps), 2) == 0.06
    assert round(2.5283 - 2.5217, 3) == 0.007 and round(2.4519 - 2.4445, 3) == 0.007


def test_figure_captions():
    """Numbers the captions quote from the computed chart data."""
    data = ROOT / "figdata/inference/04-pruning-and-sparsity"
    tuned = dict(line.split(",") for line in (data / "loss_finetuned.csv").read_text().split()[1:])
    raw = {line.split(",")[0]: float(line.split(",")[1]) for line in (data / "loss_sparsity.csv").read_text().split()[1:]}
    assert "at 30\\,\\% they end at 2.4515, level with the unpruned model given the same steps, 2.4519" in TEX
    assert tuned["0.30"] == "2.4515"
    assert round((raw["0.50"] - float(tuned["0.50"])) / (raw["0.50"] - 2.4267), 2) == 0.74
    assert round((raw["0.70"] - float(tuned["0.70"])) / (raw["0.70"] - 2.4267), 2) == 0.69
    heads = [line.split(",") for line in (data / "heads.csv").read_text().split()[1:]]
    assert sum(float(c) < 0.01 for _, b, c in heads if b == "1") == 3


def test_measured_structure():
    """The measured steps: the shapes and the machine-independent columns, never the times."""
    nofaster = (OUT / "s03_no_faster.txt").read_text(encoding="utf8")
    assert nofaster.count("3,789,508") == 3 and "90%  90.0%" in nofaster
    units = (OUT / "s07_structured.txt").read_text(encoding="utf8")
    for row in ("0%     512     942,848  2.4267", "50%     256     679,680  3.9163", "75%     128     548,096  5.5624"):
        assert row in units
    for name in ("s10_csr", "s11_flags"):
        text = (OUT / f"{name}.txt").read_text(encoding="utf8")
        assert "csr bytes (dense 262144)" in text and text.rstrip().endswith("7300")
    crossover = (OUT / "s12_crossover.txt").read_text(encoding="utf8")
    assert "95%  6.3581" in crossover
