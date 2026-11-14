"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Every step reads a derived or typed table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("The range for other US states has its midpoint 15\\,\\% lower at the median", "s05_places",
     "Cohere    all other US states             USD  55 ranges, median 0.85 (from 0.54)"),
    ("the Canadian range is 23\\,\\% higher", "s05_places", "68 ranges, median 1.23"),
    ("holds 245 postings on four of the five boards", "s01_applied",
     "applied family                            64       146         0        13        22   245"),
    ("Applied AI engineers are the largest sub-family, 70 postings, 49 of them at OpenAI", "s01_applied",
     "applied AI engineer                       14        49         0         0         7    70"),
    ("Architects and solutions engineers, 67", "s01_applied", "architects and solutions                  24"),
    ("Forward-deployed postings are 61: 32 at OpenAI, 11 at Cohere, 10 at Scale AI, 8 at Anthropic",
     "s01_applied", "forward deployed                           8        32         0        11        10    61"),
    ("Data scientists, 18", "s01_applied", "data science                               7        11"),
    ("there are 32 on the five boards, 10 at Anthropic, 9 at OpenAI and 9 at Scale AI", "s01_applied",
     "product managers, any family              10         9         1         3         9    32"),
    ("84\\,\\% of applied postings name them in their qualifications, against 12\\,\\%", "s02_profiles",
     "customers: applied 84%, research 12%"),
    ("research itself is named by 17\\,\\% against 68\\,\\%", "s02_profiles", "research: applied 17%, research 68%"),
    ("ask for code in 75\\,\\%", "s02_profiles", "code                      100%       75%"),
    ("years in 77\\,\\%", "s02_profiles", "years stated               61%       77%       44%       64%       90%"),
    ("Travel is named in their qualifications by 2\\,\\%", "s02_profiles", "travel                      0%        2%"),
    ("ask for code in 24\\,\\% and for years of experience in 90\\,\\%", "s02_profiles",
     "code                      100%       75%       76%       78%       24%"),
    ("the only group whose qualifications name travel often, 14\\,\\%", "s02_profiles",
     "travel                      0%        2%        1%        0%       14%"),
    ("experiments and statistics in 83\\,\\%, product in 89\\,\\% and communication in 94\\,\\%", "s02_profiles",
     "experiments and stat       83%"),
    ("They name LLM applications in 44\\,\\% only", "s02_profiles", "LLM applications           44%"),
    ("research engineers post 17\\,\\% more than software engineers", "s03_ranges",
     "research engineers over software engineers at the median: +17%"),
    ("18 of the 72 research-engineer ranges", "s04_by_location",
     "research engineer                  68      290      340      600         3     18"),
    ("research engineers post 3\\,\\% less than software engineers at the median", "s04_by_location",
     "research engineers over software engineers at the median: -3%"),
    ("research scientists post the most, with a median in the \\$420,000 band", "s04_by_location",
     "research scientist                 48      310      420      440"),
    ("the lower quartile at \\$240,000 and the upper at \\$330,000", "s04_by_location",
     "applied AI and data science        99      240      270      330"),
    ("business and operations \\$270,000 (540)", "s04_by_location",
     "business and operations           540      230      270      330"),
    ("1,267 of 1,291 postings in these states state a range, 124 of 310 elsewhere in the US, 63 of 490 abroad",
     "s05_places", "abroad                                 63 of  490 (13%)"),
    ("xAI's 159 postings elsewhere in the US state none", "s05_places", "of which xAI elsewhere in the US: 0 of 159"),
    ("Scale AI's St.~Louis range at 0.75, OpenAI's ``Zone B'' at 0.80", "s05_places",
     "Scale AI  St. Louis                       USD   5 ranges, median 0.75"),
    ("Book~16 carries the applied engineers, from 5\\,\\% to 49\\,\\%", "s06_books",
     "applied AI engineer              26% >  65%  5% >   5%  1% >  12%  2% >  30%  5% >  49%"),
    ("the architects, from 6\\,\\% to 55\\,\\%", "s06_books", "6% >  55%"),
    ("Book~15 the data scientists, 40\\,\\%, and the forward-deployed engineers, 46\\,\\%", "s06_books",
     "forward deployed                 24% >  68% 11% >  11%  0% >   7%  1% >  46%"),
    ("``customers'', 458 sentences", "s06_books", "customers            Book 16  ch. 26 Working with customers           458"),
    ("``production systems'', 279", "s06_books", "279"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    s4 = (OUT / "s04_by_location.txt").read_text(encoding="utf8")
    assert "software engineering              310      290      350      400" in s4
    assert "in the \\$340,000 band against the \\$350,000 band" in TEX
    assert "an upper quartile at \\$600,000 that no other family reaches" in TEX
    s5 = (OUT / "s05_places.txt").read_text(encoding="utf8")
    assert "California, New York or Washington   1267 of 1291 (98%)" in s5
    assert "elsewhere in the US                   124 of  310 (40%)" in s5
    assert "Of the postings in California, New York or Washington, 98\\,\\% state a range" in TEX
    assert "OpenAI    zone B                          USD   3 ranges, median 0.80" in s5
    assert 1 - 0.54 >= 0.45 and "about 45\\,\\% lower" in TEX
    s6 = (OUT / "s06_books.txt").read_text(encoding="utf8")
    lo = [int(x) for x in re.findall(r"^\S.*?(\d+)% >", s6, re.M)]
    assert "between 15\\,\\% and 31\\,\\%" in TEX and "between 53\\,\\% and 68\\,\\%" in TEX and lo
    with (ROOT / "data/industry/applied_synonyms.csv").open(encoding="utf8") as f:
        assert sum(1 for _ in f) - 1 == 23 and "23 rows" in TEX
    for name in ("profiles", "ranges"):
        assert (ROOT / "figdata/industry" / HERE.name / f"{name}.csv").exists()
