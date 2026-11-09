"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Timings (s01) are checked for their shape, not their digits."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/17-attention-alternatives.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/17-attention-alternatives"

CLAIMS = [
    ("after 63 steps of $a = 0.9$, one part in 760 is left", "s02_ssm_scan", "y_63 = 0.00131"),
    ("A constant input settles at $bc/(1 - a)$", "s02_ssm_scan", "y_63 = 9.9882, against b c / (1 - a) = 10.0000"),
    ("446 times larger after 64 steps", "s03_stability", "a = 1.1: a**64 = 446"),
    ("all 65\\,536 outputs of the layer are poisoned", "s03_stability", "Unstable non-finite outputs  65536  loss nan"),
    ("beats attention by 0.23", "s04_ssm_block", "ssm              13,888       162,176  passed   3.116  3.099  3.114   3.110"),
    ("2\\,496 fewer parameters per mixer", "s04_ssm_block", "attention        16,384"),
    ("3.867 against 3.808", "s05_conv_form", "val after 300 steps 3.867"),
    ("its output at position 0 depends on later tokens", "s05_conv_form",
     "FAILED: an output at or before position 0 depends on later tokens"),
    ("3.114 against 3.110", "s06_selective", "mean 3.114"),
    ("ranges from 0.59 to 1.19 over the vocabulary", "s06_selective", "0.59 to 1.19"),
    ("the chapter's best loss, 3.068", "s07_rwkv", "mean 3.068"),
    ("from 13.9 to 14.6 and 17.0", "s07_rwkv", "trained block 2: half-lives min 0.15, median 1.46, max 17.00"),
    ("the median half-life fell from 1.9 tokens to 1.4 and 1.5", "s07_rwkv", "median 1.36, max 14.60"),
    ("matches its parallel form to $6 \\times 10^{-6}$", "s08_streaming", "largest difference 6.0e-06"),
    ("3.117 in windows of 64, 3.098 in windows of 1\\,024", "s08_streaming", "windows of 1024: 3.098"),
    ("64~MiB per sequence even in our tiny model", "s08_streaming", "65,536        67,108,864"),
    ("moves by 0.06 in total variation", "s09_reset", "total variation between the two: 0.06"),
    ("the hybrid copies to 12 and fails at 16", "s10_copy_task", "hybrid        1.00   1.00   1.00   0.95   0.13   0.05"),
    ("the selective model is at 0.33 from 2 back", "s10_copy_task", "selective     0.33   0.08"),
    ("a third of the tokens from 8 back and a fifth from 16", "s10_copy_task", "ssm           1.00   0.77   0.34   0.26   0.19"),
    ("one attention block costs the selective model 0.05", "s11_hybrid", "hybrid      3.166  3.164  3.164   3.165"),
    ("131~ms against attention's 26", "s11_hybrid", "131.4"),
    ("526\\,336 bytes at 1\\,024 tokens", "s11_hybrid", "526,336"),
    ("lead on loss by 0.23 to 0.28", "s12_table", "rwkv          167,808     3.068"),
    ("the hybrid by 0.18 with half the memory", "s12_table", "hybrid        172,928     3.165"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_timing_shape():
    """Attention's time per token grows with T; the crossovers quoted sit where the chart has them."""
    rows = {int(r["T"]): {k: float(v) for k, v in r.items() if k != "T"} for r in csv.DictReader(open(FIG / "time.csv"))}
    assert rows[4096]["attention"] > 20 * rows[64]["attention"]
    assert rows[128]["ssm"] > rows[128]["attention"] and rows[256]["ssm"] < rows[256]["attention"]
    assert rows[512]["selective"] > rows[512]["attention"] and rows[1024]["selective"] < rows[1024]["attention"]
    assert rows[1024]["rwkv"] > rows[1024]["attention"] and rows[2048]["rwkv"] < rows[2048]["attention"]
    assert "between 128 and 256 tokens, the selective layer between 512 and 1\\,024" in TEX


def test_measured_cost_quoted():
    """The s01 caption quotes the captured timings rounded; the slow-down at 64 tokens is their ratio."""
    rows = [line.split() for line in (OUT / "s01_cost.txt").read_text(encoding="utf8").splitlines()[2:]]
    att = {int(r[0]): float(r[3]) for r in rows}
    ssm = {int(r[0]): float(r[4]) for r in rows}
    sel = {int(r[0]): float(r[5]) for r in rows}
    assert f"from {att[64]} microseconds at 64 tokens to {round(att[4096])} at 4\\,096" in TEX
    assert f"the linear one {round(ssm[64] / att[64])} times and the selective one {round(sel[64] / att[64])};" in TEX
    assert 6 <= min(ssm.values()) and max(list(ssm.values()) + list(sel.values())) <= 17
    assert f"costs {round(min(sel.values()))} to {round(max(sel.values()))} microseconds" in TEX
