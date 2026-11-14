"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads hand-typed tables or invented inputs, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Added together they make \\$266.0 million", "s02_sum", "total stated: $266.0M across 3 figures"),
    ("The total, \\$266.0 million", "s02_sum", "total stated: $266.0M"),
    ("Three of eight rows state a value", "s01_deals", "3 of 8 state a value"),
    ("between \\$67.7 and \\$101.5 million a year", "s03_annual", "Reddit  $ 67.7M to $101.5M a year over 2-3 years"),
    ("needs 5\\,500 rater-hours and costs between \\$126\\,500 and \\$379\\,500", "s04_labels",
     "$20/h: 5,500 rater-hours, $126,500 in all, $2.53 an item"),
    ("\\$2.53 to \\$7.59 an item", "s04_labels", "$60/h: 5,500 rater-hours, $379,500 in all, $7.59 an item"),
    ("a majority of three 84.4\\,\\%", "s05_quality", "3 raters: label right 0.844"),
    ("it takes seven raters, at \\$11.81 an item, to reach 90\\,\\%", "s05_quality",
     "7 raters: label right 0.929, $11.81 an item"),
    ("it takes seven raters, at \\$11.81 an item, to reach 90\\,\\%", "s05_quality", "fewest raters for 90%: 7"),
    ("raters right four times in five reach it with five", "s05_quality", "fewest raters for 90%: 5"),
    ("one customer was 30.3\\,\\% of its revenue", "s06_vendors", "Appen's revenue from one customer, FY2023: 30.3%"),
    ("at least 80\\,\\% of those labs use both vendors", "s06_vendors", "at least 80% would use both"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    assert round(15.247, 1) == 15.2 and round(114.749, 1) == 114.7
    assert "rose from \\$15.2 million to \\$114.7 million" in TEX
    assert 23 + 40 + 203.0 == 266.0
