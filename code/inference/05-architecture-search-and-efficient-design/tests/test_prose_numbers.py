"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/05-architecture-search-and-efficient-design.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/05-architecture-search-and-efficient-design"

CLAIMS = [
    ("which leaves 42 candidates from 105\\,024 to 553\\,536 parameters", "s01_space",
     "48 shapes in the grid, 42 under 600,000 parameters"),
    ("which leaves 42 candidates from 105\\,024 to 553\\,536 parameters", "s01_space",
     "parameters from 105,024 to 553,536"),
    ("does 545\\,kFLOP per token; the narrow one of 64 with four blocks does 494", "s01_space",
     "128       1   4     341,376              545"),
    ("does 545\\,kFLOP per token; the narrow one of 64 with four blocks does 494", "s01_space",
     " 64       4   4     270,720              494"),
    ("The best of ten random picks is 64 wide with one block: 3.5785", "s05_random",
     " 64      2       1   4     121,536    823  3.5785"),
    ("a model of 121\\,536 parameters takes 823 steps and one of 442\\,080 only 226", "s05_random",
     " 96      4       3   4     442,080    226  4.2444"),
    ("The quarter budget ranks the ten well, Spearman 0.89", "s06_proxy", "Spearman 0.891, Kendall 0.778"),
    ("it puts the full budget's third first", "s06_proxy", " 64       2   2        3.6855     3    4.2727     1"),
    ("the pick is the best of all 42, for 8 budgets in all", "s07_halving",
     "pick: d 64, heads 2, layers 1, ff 2: 3.4413 for 8.00 budgets in all"),
    ("All eight subnets land within 0.024 of each other", "s08_supernet", "     2     192                    3.4088"),
    ("All eight subnets land within 0.024 of each other", "s08_supernet", "     1      64                    3.4325"),
    ("Spearman $-0.86$", "s09_rank_collapse", "Spearman -0.857, Kendall -0.714"),
    ("scores 3.4089 alone", "s09_rank_collapse", "     1      64  3.4325     8  3.4089     1"),
    ("Every subnet ends between 5.21 and 5.22", "s10_supernet_lr", "     1      64                    5.2172"),
    ("barely below the frequency model's 5.29", "s10_supernet_lr",
     "a model that knows only how often each token occurs: 5.2892"),
    ("DARTS picks two convolutions, the only pair that solves the task", "s11_darts", "DARTS picks ['conv', 'conv']"),
    ("a convolution and a mean almost (0.970)", "s11_darts", "  conv pool  0.970"),
    ("The decision rests on a margin, 0.49 against 0.25", "s11_darts",
     "step 1500: edge 1 skip conv pool 0.25 0.49 0.25"),
    ("the random winner's single-seed number, 3.5785, was its worst of three", "s13_seeds",
     "random search, 1st  3.5785  3.5211  3.5219   3.5405"),
    ("the 2-head finalist's by 0.006 to 0.015", "s13_seeds", "halving, 2 heads    3.4413  3.4467  3.4415"),
    ("the 2-head finalist's by 0.006 to 0.015", "s13_seeds", "halving, 4 heads    3.4471  3.4613  3.4524"),
    ("two key-value heads halve BASE's cache, one quarters it", "s14_design_rules",
     "1 key-value head(s) for 4 query heads: 844,544 parameters, 1,024 bytes"),
    ("has 8.4 times fewer weights", "s14_design_rules", "17,536 weights against 147,456, 8.4 times fewer"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_claims_from_several_rows():
    assert round(3.4325 - 3.4088, 3) == 0.024
    assert round(5.2892 - 5.2115, 2) == 0.08 and round(5.2172 - 5.2114, 3) == 0.006
    assert [round(b - a, 3) for a, b in ((3.4413, 3.4471), (3.4467, 3.4613), (3.4415, 3.4524))] == [0.006, 0.015,
                                                                                                    0.011]
    assert [round(b - a, 2) for a, b in ((3.5785, 3.6154), (3.5211, 3.6477), (3.5219, 3.6293))] == [0.04, 0.13, 0.11]
    assert round(3.5785 - 3.5211, 3) == 0.057 and round(3.5785 - 3.4413, 2) == 0.14
    assert 528 * 64 * 2 + 64 * 64 + 2 * 64 + (4 * 64 + 4 * 64 * 64 + 64 * 128 + 128 + 128 * 64 + 64) == 105_024


def test_grid_figure_data():
    rows = [line.split(",") for line in (FIG / "grid.csv").read_text().split()[1:]]
    assert len(rows) == 42
    best = min(rows, key=lambda r: float(r[5]))
    assert best[:4] == ["64", "2", "1", "2"] and best[5] == "3.4413" and best[7] == "1" and best[8] == "2"
    assert "The best of the 42 is 3.4413: 64 wide, 2 heads, one block, a feed-forward of 2" in TEX


def test_measured_structure():
    """The measured steps: shapes and exact columns, never the times."""
    latency = (OUT / "s02_latency.txt").read_text(encoding="utf8")
    assert latency.count("\n") == 9 and "128      4       1   4     341,376              545" in latency
    ops = (OUT / "s03_count_ops.txt").read_text(encoding="utf8")
    assert re.search(r"128       1              545\s+55 ", ops) and re.search(r" 64       4              494\s+157 ", ops)
    assert "42 candidates" in (OUT / "s04_predictor.txt").read_text(encoding="utf8")
    objective = (OUT / "s12_objective.txt").read_text(encoding="utf8")
    assert objective.count("\n") == 15 and "lambda 3.0" in objective
