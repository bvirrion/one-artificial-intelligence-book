"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/16-cheaper-attention.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
COPY = (ROOT / "figdata/language-models/16-cheaper-attention/copy.csv").read_text(encoding="utf8")

CLAIMS = [
    ("4\\,096 bytes per token for the base model", "s01_cost", "base model, float32: 4,096 bytes per token"),
    ("Half a megabyte for one context of our base model", "s01_cost", "512 KiB for a full context of 128"),
    ("needs 512~KiB per token in 16 bits, 4~GiB for one context", "s01_cost",
     "512 KiB per token, 4.0 GiB for 8,192 tokens"),
    ("with 8 key-value heads, a quarter", "s01_cost", "128 KiB per token, 1.0 GiB for 8,192 tokens"),
    ("12\\,288 fewer parameters in two layers", "s02_share", "parameters 171,264 -> 158,976"),
    ("The model is still causal", "s02_share", "assert_causal: passed"),
    ("Each halving of the groups halves the cache", "s03_group_count", "64\n     2                  4"),
    ("refuses three groups", "s04_group_crash", "ValueError: 8 heads do not split into 3 groups"),
    ("with a message about tensor sizes", "s04_group_crash", "must match the size of tensor b (6)"),
    ("two groups cost 0.014 and one group 0.023", "s05_groups", "     2     163,072   3.351  3.350  3.348   3.350"),
    ("against seed ranges of 0.003 to 0.016", "s05_groups", "3.359  0.016"),
    ("raises the loss by 0.023", "s06_memory", "+0.0228"),
    ("Two groups sit between, at 0.014", "s06_memory", "+0.0135"),
    ("1\\,024 bytes per token for four heads, 256 for one", "s06_memory", "     1                              256"),
    ("every row from the third on reads exactly three positions", "s07_window_mask", ""),
    ("The measured reach equals $N(w - 1)$ in all six models", "s08_receptive", "N = 3, w = 4: reaches 9 back; N (w - 1) = 9"),
    ("a window of 4 is better than full attention by 0.13", "s09_window_loss", "     4            6   3.204  3.203  3.206   3.204  0.003"),
    ("by 0.13, twenty times the seeds' ranges", "s09_window_loss", "  full           63   3.340  3.334  3.335   3.336  0.006"),
    ("the copy is perfect up to 6 places back and at chance from 7 on", "s10_copy_task",
     "       8                   7                       0.06             1.00"),
    ("Full attention copies at every distance", "s10_copy_task", "      12                  11                       0.06             1.00"),
    ("the window of 8 copies from 11 back at 0.92", "s11_table", "window 8          +0.0001             8,192         1.00          0.92"),
    ("only the window of 4 loses the copies", "s11_table", "window 4          -0.1320             4,096         0.06          0.06"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_copy_chart_caption():
    rows = {int(r.split(",")[0]): [float(x) for x in r.split(",")[1:]] for r in COPY.splitlines()[1:]}
    assert all(rows[b][0] == 1.0 for b in range(1, 7)) and all(rows[b][0] < 0.1 for b in range(7, 16))
    assert rows[12][1] == 1.0 and rows[13][1] < 0.1 and rows[14][1] < 0.1
    assert all(rows[b][2] == 1.0 for b in rows)
    assert "the window of 8 falls to chance at 13, short of its 14" in TEX


@pytest.mark.reference
def test_curve_gaps():
    """The window's lead after 500 steps, from the cached curves: quoted as 0.22."""
    import statistics
    import sys

    sys.path.insert(0, str(HERE / "exercises"))
    from attn import run

    assert "from 0.22 after 500 steps to 0.13 at 1\\,500 and 0.08 at 6\\,000" in TEX
    window = statistics.mean(run(seed, window=4)["curve"][0] for seed in (1, 2, 3))
    full = statistics.mean(run(seed)["curve"][0] for seed in (1, 2, 3))
    assert round(full - window, 2) == 0.22
