"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads hand-typed tables or invented inputs with a fixed seed, so all are exact everywhere."""
import re
from datetime import date
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("The dearest blended price in the table is 229 times the cheapest", "s01_prices", "dearest / cheapest blended: 229x"),
    ("Our fit on the six points gives 42.6 times a year", "s02_decline", "our fit on 6 points: 42.6x a year"),
    ("a price that halves every 2.2 months", "s02_decline", "price halves every 2.2 months"),
    ("fell from \\$30 to \\$10 blended in 1.7 years", "s02_decline", "30.000 to 10.000, x0.33 in 1.7 years"),
    ("Claude's Haiku by four times", "s02_decline", "0.500 to  2.000, x4.00"),
    ("Gemini's Flash by 6.48 times", "s02_decline", "0.131 to  0.850, x6.48"),
    ("The median subscriber uses 2.00 million tokens", "s03_usage", "50th percentile      2.00"),
    ("the mean 11.48 million", "s03_usage", "mean                11.48"),
    ("the heaviest 2\\,345.52 million", "s03_usage", "heaviest          2345.52"),
    ("the typical one costs \\$4.00 to serve, a margin of 80\\,\\%", "s04_typical", "costs $4.00 to serve"),
    ("the typical one costs \\$4.00 to serve, a margin of 80\\,\\%", "s04_typical", "typical subscriber: 80%"),
    ("The typical subscriber pays \\$20.00 and costs \\$4.00, a margin of 80\\,\\%", "s04_typical", "pays $20.00"),
    ("the heaviest one per cent cost \\$66\\,156 more than they pay", "s05_tail", "2,000    68,156   -66,156"),
    ("The lightest half yield \\$93\\,036 of margin", "s05_tail", "100,000     6,964    93,036"),
    ("The plan's gross margin is $-14.8$\\,\\%, and the heaviest 1\\,\\% cause 29.7\\,\\% of the cost", "s05_tail",
     "gross margin -14.8%; the heaviest 1% cause 29.7% of the cost"),
    ("A cap of 50 million tokens touches 4.7\\,\\% of subscribers and turns the margin to 26.7\\,\\%", "s06_caps",
     "50      4.7%           63.9%          26.7%"),
    ("touches 19.5\\,\\% and gives 62.8\\,\\%", "s06_caps", "10     19.5%           32.4%          62.8%"),
    ("At 10\\,\\% a month the run-rate is 1.60 times the trailing year's revenue", "s07_runrate",
     "10%     10,745                6,711           21,063                  1.60"),
    ("at 20\\,\\%, 2.25 times the trailing year", "s07_runrate", "35,290          314,653                  2.25"),
    ("was 1.96 times the trailing year's revenue", "s08_filed", "run-rate $9bn = 1.96x trailing"),
    ("2.01 times, with the last quarter's revenue times four at \\$67.8 billion", "s08_filed",
     "2026-Q3: quarter x4 $67.8bn, trailing four quarters $35.3bn, run-rate $71bn = 2.01x trailing"),
    ("36.6\\,\\% in 2023, $-94.8$\\,\\% in 2024, 39.5\\,\\% in 2025 and 85.5\\,\\% in the first nine months of 2026",
     "s08_filed", "2023 36.6%, 2024 -94.8%, 2025 39.5%, 2025-9M 29.4%, 2026-9M 85.5%"),
    ("A decline of 42.6 times a year at a fixed capability", "s02_decline", "42.6x a year"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    assert 5.5 < 11.48 / 2.00 < 6 and "the mean here is almost six times the median" in TEX
    gap = (date(2024, 8, 12) - date(2024, 3, 4)).days / 30.44
    assert round(gap) == 5 and "the two are only five months apart" in TEX
    assert round(10_745 / 21_063, 1) == 0.5 and "about half the next year's" in TEX
    assert 79_329 + 66_156 > 93_036 + 22_826 and "the heaviest tenth lose more than all the rest earn" in TEX
    assert 66_156 > 93_036 + 22_826 - 79_329 and "more than the margin of all the others together" in TEX
    assert 30 * 10_000 > 229_624 and "At \\$30 the same subscribers leave the plan in profit" in TEX
    assert 3_387 + 5_558 + 9_863 == 18_808 and "compute and infrastructure cost \\$18.8 billion" in TEX
    assert 20.0 / 2.0 == 10 and "peaks where usage reaches ten million tokens" in TEX
    assert 1.60 <= 1.96 <= 2.01 <= 2.25 and "in the range that" in TEX
    assert round(1 - 4_812 / 33_242, 3) == 0.855 and "a gross margin of 85.5\\,\\% and an operating loss" in TEX
