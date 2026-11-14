"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads hand-typed tables, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Each rebuilt date is 21 days before", "s02_wrong_origin", "stated 2025-02-02  -21 days"),
    ("Llama~3.1 405B, at 3.8 times", "s03_threshold", "3.80e+25    3.800"),
    ("PaLM sits 0.59 orders of magnitude below, GPT-3 1.50", "s03_threshold", "0.256          0.59"),
    ("PaLM sits 0.59 orders of magnitude below, GPT-3 1.50", "s03_threshold", "0.031          1.50"),
    ("Llama~3.1 405B's within a factor of 1.4", "s04_estimate", "band: 1.4x between methods"),
    ("DeepSeek-V3's estimates span 18.1 times, from $3.29\\times10^{24}$ to $5.96\\times10^{25}$",
     "s04_estimate", "band: 18.1x between methods"),
    ("the 8-bit hardware estimate lands 1\\,\\% below it", "s04_estimate",
     "hardware, 8-bit peak      9.93e+24  below 10^25 by  1.01x"),
    ("the total-parameter reading lands six times above it", "s04_estimate",
     "6PD, all parameters       5.96e+25  above 10^25 by  5.96x"),
    ("it puts the model 1.34 to 2.67 times below", "s04_estimate", "below 10^25 by  2.67x"),
    ("it puts the model 1.34 to 2.67 times below", "s04_estimate", "below 10^25 by  1.34x"),
    ("The two new prohibitions apply in 19~days", "s05_status", "in 19 days   new prohibitions"),
    ("must comply in 262", "s05_status", "in 262 days  GPAI models already on the market"),
    ("in 384 and 628", "s05_status", "in 384 days  high-risk: Annex III (was 2026-08-02)"),
    ("in 384 and 628", "s05_status", "in 628 days  high-risk: Art. 6(1) and Annex I (was 2027-08-02)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    assert abs(5.52 / 5.48 - 1) < 0.01 and "within 1\\,\\% of each other" in TEX
    assert (2027 - 2026) * 12 + (12 - 8) == 16 and "moved by 16 and 12 months" in TEX
    assert (2028 - 2027) * 12 == 12
    assert sum(1 for x in (3.14e23, 6.31e23, 5.76e23, 2.56e24, 3.8e25) if x > 1e23) == 5
    assert "All five are above $10^{23}$" in TEX
