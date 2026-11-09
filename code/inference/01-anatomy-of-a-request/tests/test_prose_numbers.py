"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Measured steps are recaptured on a quiet machine, so for them only lines that do not depend on timing are checked."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/01-anatomy-of-a-request.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Same total of 4\\,000~ms and same mean of 40~ms", "s08_mean_lie", "total 4000 ms, mean 40.0 ms"),
    ("The median is 40 against 25, the 99th percentile 40 against 400", "s08_mean_lie", "p50 25.0, p99 400.0"),
    ("the same 101 tokens", "s09_tokenise_time", "101 tokens."),
    ("does 1\\,723\\,968 FLOPs", "s11_predict", "   1    1,723,968"),
    ("\\texttt{index out of range in self}", "s12_prompt_too_long", "IndexError: index out of range in self"),
    ("because it keeps only the last 128 tokens", "s12_prompt_too_long", "133 tokens out; each step reads only the last 128"),
    ("500~ms to the first token, gaps of 100~ms, 800~ms in all, 5 tokens per second", "s13_report",
     "tokens 4  ttft_ms 500.00  itl_mean_ms 100.00  itl_p99_ms 100.00  e2e_ms 800.00  output_tokens_per_s 5.00"),
    ("with 4\\,654 it is narrow", "s07_percentiles", "ITL over 4654 samples"),
    ("Two hundred requests", "s07_percentiles", "TTFT over 200 samples"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_buffered_reader_sees_zero_gaps():
    """The structure of the failure, whatever the machine: no flush, all gaps zero; a flush, gaps above zero."""
    lines = (OUT / "s03_buffered.txt").read_text(encoding="utf8").splitlines()
    assert "mean gap 0.00 ms, largest gap 0.00 ms" in lines[1]
    assert "flush=True" in lines[2] and "mean gap 0.00" not in lines[2]


def test_the_bootstrap_interval_at_fifty_ends_at_the_value():
    """At n=50 the p99 is nearly the sample maximum, so the bootstrap's upper end sits within rounding of it."""
    line = next(row for row in (OUT / "s07_percentiles.txt").read_text().splitlines() if "n=   50" in row)
    value, high = float(line.split(":")[1].split()[0]), float(line.split("to")[1].split(",")[0])
    assert high - value < 0.05
