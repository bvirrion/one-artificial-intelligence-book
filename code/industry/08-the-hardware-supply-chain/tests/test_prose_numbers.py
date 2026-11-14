"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads hand-typed tables or invented inputs, so all are exact everywhere."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("SK~hynix 64\\,\\%, Samsung 33\\,\\%, Micron 21\\,\\%", "s03_mixed", "Samsung    33%  (revenue, 2026Q2)"),
    ("together they add up to 118\\,\\%", "s03_mixed", "total 118%, HHI 5,626"),
    ("the index on them is 5\\,626, against 3\\,913", "s03_mixed", "total 101%, HHI 3,913"),
    ("between 5\\,428 and 5\\,477 in the second quarter of 2026", "s02_hhi",
     "2026Q2  pure-foundry share         99%   5,428-5,477"),
    ("HBM by revenue fell from 4\\,762 to 3\\,913", "s02_hhi", "HBM                2025Q2  revenue                   100%         4,762"),
    ("4\\,762 by revenue and 4\\,574 by shipments", "s02_hhi", "2025Q2  shipments                 100%         4,574"),
    ("EUV lithography is at the maximum, 10\\,000", "s02_hhi", "10,000"),
    ("grow by 14.7\\,\\% a year from 2024 to 2030", "s04_power", "IEA world 2024-2030: 14.7% a year"),
    ("grew by 13.1\\,\\% a year from 2014 to 2023", "s04_power", "LBNL US 2014-2023: 13.1% a year"),
    ("between 13.1 and 26.9\\,\\% a year", "s04_power", "2023-2028: 13.1% to 26.9% a year"),
    ("100\\,000 GPUs need 166~MW and, drawing it all year, 1.45~TWh", "s05_site",
     "100,000 GPUs at PUE 1.3: 166 MW; 1.45 TWh a year at full draw; 134,554 households"),
    ("134\\,554 average American homes", "s05_site", "134,554 households"),
    ("0.82\\,\\% of all US data centres' use in 2023", "s05_site", "0.82% of US data centres in 2023"),
    ("the A100's TPP is 4\\,992", "s06_controls", "A100 SXM  TPP  4,992  link 600"),
    ("the H100's and H200's are 15\\,832", "s06_controls", "H200 SXM  TPP 15,832"),
    ("about 49\\,899 H100s", "s07_caps", "790,000,000 TPP = 49,899 H100s"),
    ("about 1\\,699 a year", "s07_caps", "26,900,000 TPP = 1,699 H100s"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    out = (OUT / "s02_hhi.txt").read_text(encoding="utf8")
    assert "5,428-5,477" in out and 5477 - 5428 == 49 and "moves it by 49 points" in TEX
    assert round(193_737 / 1e3, 1) == 193.7 and round(215_938 / 1e3, 1) == 215.9 and round(47_525 / 1e3, 1) == 47.5
    assert "\\$193.7 billion" in TEX and "\\$215.9 billion" in TEX and "\\$47.5 billion" in TEX
    power = list(csv.DictReader((ROOT / "data/industry/power.csv").open(encoding="utf8")))
    us_share = next(float(r["value"]) for r in power if r["scope"].startswith("US share"))
    assert round(us_share / 100 * 415) == 187 and "is 187~TWh" in TEX
