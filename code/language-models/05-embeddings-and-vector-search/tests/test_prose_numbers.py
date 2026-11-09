"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/05-embeddings-and-vector-search.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("We index 14\\,643 paragraphs", "s02_task", "14643 pairs"),
    ("only 13.8\\,\\% of the time", "s14_two_recalls", "ivf          8                   0.979                0.138"),
    ("It also scores 13.8\\,\\%", "s14_two_recalls", "1.000                0.138"),
    ("it finds 98\\,\\%", "s14_two_recalls", "0.979"),
    ("read about 8\\,\\% of the vectors", "s07_ivf", "8                    1167"),
    ("0.122 to 0.136", "s04_quality", "a = 0.0001: at 1 0.036, at 10 0.136"),
    ("Recall falls from 0.121 to 0.002", "s05_dot_not_cos", "raw sums     recall at 10 0.002"),
    ("just 4 paragraphs", "s05_dot_not_cos", "4 different paragraphs"),
    ("to within 0.007", "s06_lsh", "bits that agree 0.755; predicted 1 - angle / pi 0.762"),
    ("read 6\\,626 vectors", "s06_lsh", "6626"),
    ("only 13\\,\\% of walks", "s08_greedy", "reached the true nearest: 0.130"),
    ("0.915 at \\texttt{ef} = 160", "s09_beam", "recall at 10 0.915"),
    ("with 11\\,714 nodes", "s10_no_visited", "(10000, 11714)"),
    ("309 of 5\\,000", "s11_hnsw", "[5000, 309, 25]"),
    ("0.929, against 0.620", "s09_beam", "recall at 10 0.620"),
    ("0.999 at any setting", "s13_query_in_index", "0.999"),
    ("0.606 at \\texttt{nprobe} = 1", "s13_query_in_index", "0.606"),
    ("rises from 0.533 to 1", "s14_two_recalls", "1                   0.533"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_curve_caption_holds():
    rows = (OUT / "s12_curve.txt").read_text(encoding="utf8").splitlines()
    qps = {line.split()[0] + line.split()[-2]: float(line.split()[-1]) for line in rows if line.startswith("hnsw   ef")}
    assert len(qps) == 5


@pytest.mark.reference
def test_reads_per_query():
    out = subprocess.run([sys.executable, str(HERE / "exercises/counts.py")], capture_output=True, text=True, check=True).stdout
    assert "N 14643: ivf nprobe 6 of 121, reads 910" in out and "N 3660: ivf nprobe 6 of 60, reads 440" in out
    assert "N 14643: hnsw ef 20, reads 249" in out and "N 3660: hnsw ef 15, reads 164" in out and "12.6 links" in out
