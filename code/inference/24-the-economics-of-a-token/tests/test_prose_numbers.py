"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step of this chapter is exact."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/24-the-economics-of-a-token.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/24-the-economics-of-a-token"

CLAIMS = [
    ("28 cents a million tokens", "s01_formula", "utilisation 100%: $0.278"),
    ("the same machine costs 93 cents", "s01_formula", "utilisation  30%: $0.926"),
    ("A cent a million tokens", "s02_laptop", "the whole laptop: $0.0646 an hour, $0.0106 a million tokens"),
    ("it is 12\\,\\% of the laptop's hourly cost", "s02_laptop", "12% of the total"),
    ("26.3 \\% for the autoscaled fleet", "s03_utilisation", "26.3% of slots used, cost x3.8"),
    ("17.2 \\% for the fixed one", "s03_utilisation", "17.2% of slots used, cost x5.8"),
    ("127 sequences of 1\\,000 tokens", "s04_hardware", "H100 SXM     : batch 127"),
    ("produces 2\\,842 tokens a second", "s05_latency", "A100 80GB SXM at batch 127: 2842 tokens/s, 44.7 ms"),
    ("at a batch of 16 only 2\\,381", "s05_latency", "H100 SXM      at batch  16: 2381 tokens/s,  6.7 ms"),
    ("run only 11 sequences and costs 80 cents", "s05_latency", "A100 batch  11 $0.795;  H100 batch  35 $0.363"),
    ("26 cents for 6.7 billion, 50 for 13", "s06_model_size", "13.0B on 1 H100: batch  65,  2563 tokens/s, $0.498"),
    ("1.11 dollars for 32.5 and 1.86 for 65.2", "s06_model_size", "65.2B on 4 H100: batch  72,  2749 tokens/s, $1.855"),
    ("an output token costs 7 to 15 times", "s07_phases", "decode $0.257: x14.9"),
    ("an output token costs 7 to 15 times", "s07_phases", "decode $0.257: x7.4"),
    ("costs more than 70 times the prefill it saves", "s08_cache", "keeping them  300 s in GPU memory: $  2.5068, x  72.6"),
    ("within about 4 seconds", "s08_cache", "a hit pays if it comes within 4.1 s"),
    ("The chat mix's real blended price is 3.85, the agent's 2.50", "s09_blended", "blended $3.85"),
    ("chat is 77\\,\\% input", "s09_blended", "input 76.9% of tokens"),
    ("and the agent mix 94\\,\\%", "s09_blended", "input 93.7% of tokens"),
    ("from 52 cents to 3.73 dollars a million", "s10_sensitivity", "$0.521 to $3.726"),
    ("busy 35\\,\\% of the time in requests", "s11_batch_tier", "interactive only : 35.1% of capacity"),
    ("1.56 batch requests for each interactive one", "s11_batch_tier", "37.9 million, 1.56 for each"),
    ("falls from 132 to 51 worker-hours a million", "s11_batch_tier", "90.0% of capacity,  51.4 worker-hours"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(4.59 / 3.19 - 1, 2) == 0.44 and round(4962 / 2842 - 1, 2) == 0.75
    assert "costs 44\\,\\% more an hour and produces 75\\,\\% more tokens" in TEX
    assert round(6 / 3.85 - 1, 2) == 0.56 and round(6 / 2.50 - 1, 2) == 1.40
    assert round((254 * 2 + 10) / 255, 2) == 2.03 and "would blend to about 2.03" in TEX
    assert round(80 - 2 * 6.7, 1) == 66.6 and "the 66.6\\,GB the weights leave" in TEX


def test_figure_data():
    rows = list(csv.DictReader((FIG / "tornado.csv").open()))
    assert [r["input"] for r in rows] == ["context", "utilisation", "bandwidth", "price", "tpot"]
    hw = {r["tpot"]: r for r in csv.DictReader((FIG / "hardware.csv").open())}
    assert float(hw["10"]["a100"]) == pytest.approx(0.795, abs=1e-3) and float(hw["50"]["h100"]) < float(hw["50"]["a100"])
    assert len(list(csv.DictReader((FIG / "utilisation.csv").open()))) == 20
