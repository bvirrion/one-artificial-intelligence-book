"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Steps 1-6 and 8 read hand-typed tables or generate seeded data and are exact everywhere; step 7 runs the base model,
exact on this machine (reference)."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("24 rows from 8 organisations, 16 of them papers", "s01_releases", "'paper': 16"),
    ("BERT came 16.0 months after the transformer paper, GPT-3 35.5 months", "s02_gaps", "GPT-3                       35.5 months"),
    ("followed its instruction-tuning paper by 8.9 months", "s02_gaps", "ChatGPT                      8.9 months after InstructGPT"),
    ("by 31.5 to 36.9 months", "s02_gaps", "Claude 3.7 Sonnet           36.9 months"),
    ("rises smoothly from 13.0\\,\\% to 95.3\\,\\%", "s03_digits", "size 8: digits right  95.3%"),
    ("0.0\\,\\% up to size 4 and 69.7\\,\\% at size 8", "s04_exact", "exact k=8    0.0%   0.0%   0.0%   0.0%   2.2%  19.5%  47.8%  69.7%"),
    ("from size 5 for one digit to size 8 for eight", "s04_exact", "above 50% from size 8"),
    ("47.8\\,\\% against 48.1\\,\\% at size 7", "s05_metric", "  7   91.3%   47.8%   48.1%"),
    ("15.7\\,\\% against 2.1\\,\\% at size 5", "s05_metric", "  5   61.8%   15.7%    2.1%"),
]
ARXIV = [
    ("growth by a factor of 26.4, fastest from 2018 to 2021", "s06_arxiv", "2025 over 2016: x26.4"),
    ("146 titles in 2016", "s06_arxiv", "2016:   146 titles"),
    ("grew by a factor of 292 from 2017 to 2025, fastest in 2019, when it multiplied by 5.29", "s08_literal",
     "2019:   164 titles,  35% of the hits x5.29"),
    ("By 2022 it was in 85\\,\\% of the search's results", "s08_literal", "2022: 2,005 titles,  85% of the hits"),
    ("between 13 and 23\\,\\% a year", "s08_literal", "2023: 2,464 titles,  86% of the hits x1.23"),
]
REFERENCE = [
    ("is $-3.358$ with no example and $-3.614$ with three", "s07_icl", " 3           78.4              -3.614                15.4%"),
    ("falls from 24.1\\,\\% to 15.4\\,\\%", "s07_icl", " 0           16.6              -3.358                24.1%"),
]


def check(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.parametrize("phrase,step,printed", CLAIMS + ARXIV)
def test_claim(phrase, step, printed):
    check(phrase, step, printed)


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", REFERENCE)
def test_reference_claim(phrase, step, printed):
    check(phrase, step, printed)


def test_hand_figures():
    import csv
    rows = list(csv.DictReader((ROOT / "data/industry/arxiv_transformer.csv").open(encoding="utf8")))
    assert sum(int(r["search_hits"]) for r in rows) == 15914 and "15\\,914 in ten years" in TEX
    assert "Only 6 of the 146 contain" in TEX and rows[0]["literal_titles"] == "6"
    assert round(175e9 / 942_848, -3) == 186_000 and "942\\,848 parameters, about 186\\,000 times fewer" in TEX
    assert "by at most 20.4 points" in TEX and round(64.03 - 43.59, 1) == 20.4
