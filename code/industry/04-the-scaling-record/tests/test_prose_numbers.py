"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads a hand-typed table or the derived Epoch AI table, so all are exact everywhere."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/industry" / HERE.name

CLAIMS = [
    ("Gopher is the exception, at a ratio of 0.80", "s02_estimate", "stated 6.31e+23  ratio 0.80"),
    ("For four rows the rule lands within 2\\,\\%", "s02_estimate", "stated 5.76e+23  ratio 1.02"),
    ("For four rows the rule lands within 2\\,\\%", "s02_estimate", "stated 2.56e+24  ratio 0.99"),
    ("DeepSeek-V3 at $5.96\\times10^{25}$ operations, 1.57 times Llama~3.1 405B", "s03_moe",
     "DeepSeek-V3     5.96e+25 FLOP   x1.57 of Llama 405B"),
    ("the rule gives $3.29\\times10^{24}$ operations, a factor of 18.1", "s04_active", "3.29e+24 FLOP   (total/active = 18.1)"),
    ("Epoch AI's estimate of $3.3\\times10^{24}$", "s04_active", "Epoch's estimate         : 3.3e+24 FLOP"),
    ("\\$5.576M", "s04_active", "x $2/h = $5.576M"),
    ("with 481 models from 2010 on", "s05_trend", "481 models, 2010-05-13"),
    ("The doubling time is 5.7 months, with a 95\\,\\% bootstrap interval of 5.4 to 6.1", "s05_trend",
     "doubling time 5.7 months (95% bootstrap 5.4-6.1)"),
    ("runs from 4.7 to 5.7 months", "s06_selection", "all models from 2018      392 models: doubles every   4.7 months"),
    ("runs from 4.7 to 5.7 months", "s06_selection", "all models                481 models: doubles every   5.7 months"),
    ("saw 1.1 to 1.7 tokens per parameter", "s07_tokens", "Gopher             1.1 tokens per parameter"),
    ("Chinchilla, at 20.0", "s07_tokens", "Chinchilla        20.0 tokens per parameter"),
    ("38.5 for Llama~3.1 405B, and 400.0 per active parameter for DeepSeek-V3", "s07_tokens",
     "DeepSeek-V3      400.0 tokens per parameter  (per active parameter)"),
    ("from 14.8 GFLOP/s to 52.5", "s08_hardware", "52.5 GFLOP/s per dollar"),
    ("a doubling time of 52 months", "s08_hardware", "doubling time 52 months"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    rows = list(csv.DictReader((ROOT / "data/industry/epoch_models.csv").open(encoding="utf8")))
    conf = [r["confidence"] for r in rows]
    assert (conf.count("Confident"), conf.count("Likely"), conf.count("Speculative")) == (283, 139, 59)
    assert "283 labelled Confident, 139 Likely and 59 Speculative" in TEX
    big = [r for r in rows if float(r["compute"]) >= 1e26]
    assert len(big) == 4 and [r["confidence"] for r in big].count("Likely") == 3
    assert "Three of its four rows above $10^{26}$ are Likely and one Speculative" in TEX
    trend = list(csv.DictReader((FIG / "trend.csv").open(encoding="utf8")))
    ratios = [round(float(r["top"]) / float(r["all"]), -1) for r in trend]
    assert ratios == [50, 250] and "50 times above the line through all of them in 2010, and 250 times" in TEX
    assert round(2 ** (12 / 5.7)) == 4 and "a factor of about four a year" in TEX
