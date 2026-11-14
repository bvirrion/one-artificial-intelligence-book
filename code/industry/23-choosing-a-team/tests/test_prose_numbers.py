"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Steps 1-3 and 6-7 read typed or derived tables and are exact everywhere; steps 4
and 5 draw seeded paths, exact on the machine that wrote the book (reference)."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Two offers state the same annual total, \\$400,000", "s02_headline", "headline     400,000"),
    ("Both offers come to \\$400,000 a year, and the verdict calls them the same offer", "s02_headline",
     "verdict: the same offer"),
    ("the second has paid \\$183,333, its salary, against the first's \\$275,000", "s03_by_month",
     "B private            100k     183k     400k"),
    ("A leads in 11 months of the 48, B in 24, and they are equal in 13", "s03_by_month",
     "months of 48 with A ahead 11, B ahead 24, equal 13"),
    ("by at most \\$16,667", "s03_by_month", "B's largest lead 16,667"),
    ("In cash, B is behind in every month and ends at \\$800,000", "s03_by_month",
     "B in cash            100k     183k     200k     217k     300k     400k     600k     800k"),
    ("a grant of \\$400,000 vesting quarterly after a one-year cliff", "s01_offer", "grant                  400,000"),
    ("A cliff is stated in 2 of the 9 rows", "s06_filings", "a cliff stated in 2 of 9 rows"),
    ("Of 2,091 postings, 927 mention equity and none says how much", "s07_postings",
     "equity mentioned in 927 of 2091 postings; an amount in 0"),
    ("645 OpenAI and 75 Cohere postings", "s07_postings", "OpenAI          833           651           645"),
    ("109 Scale AI, 90 xAI and 8 Anthropic postings", "s07_postings", "xAI             294            83             0        90"),
]
SEEDED = [
    ("on 71\\,\\% of them", "s04_price_paths", "B below A on 71% of paths"),
    ("B's median is \\$1,185,000 against A's \\$1,533,000", "s04_price_paths", "P50   1185k"),
    ("its tenth percentile \\$883,000 against \\$1,355,000", "s04_price_paths", "P10    883k"),
    ("the P90 of \\$2,601,000", "s04_price_paths", "P90   2601k"),
    ("an event comes within four years on 48\\,\\% of the paths and within seven on 69\\,\\%; on the other 31\\,\\%",
     "s05_liquidity", "event within 4 years 48%, within 7 years 69%; forfeited 31%"),
    ("B's mean falls to \\$1,338,000, its median to \\$1,079,000", "s05_liquidity",
     "B private  mean   1338k  P10    800k  P50   1079k"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", SEEDED)
def test_seeded_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    assert "A public             150k     275k     400k" in (OUT / "s03_by_month.txt").read_text(encoding="utf8")
    assert "seven firms' filings" in TEX and "27.9 million shares at \\$5.61" in TEX
    pct = (ROOT / "figdata/industry" / HERE.name / "percentiles.csv").read_text(encoding="utf8").splitlines()
    assert pct[-1].split(",")[2].startswith("7263") and "to \\$7.3 million at P99" in TEX
    assert "1600k" in (OUT / "s04_price_paths.txt").read_text(encoding="utf8") and "\\$1.6 million" in TEX
    for name in ("by_month", "percentiles"):
        assert (ROOT / "figdata/industry" / HERE.name / f"{name}.csv").exists()
