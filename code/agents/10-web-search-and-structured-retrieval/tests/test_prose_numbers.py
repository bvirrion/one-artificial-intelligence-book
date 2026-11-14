"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Numbers the prose derives are recomputed; the figure data is checked against the
outputs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/10-web-search-and-structured-retrieval.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/10-web-search-and-structured-retrieval"

CLAIMS = [
    ("On a simulated web of 345 pages about 120 invented entities", "s01_web",
     "120 entities, 345 pages"),
    ("the top page is right 0.860 of the time", "s02_fetch",
     "facts that never change: 200, top page right today 0.860"),
    ("right today 0.345 of the time, and right on its own date 0.810", "s02_fetch",
     "facts that change      : 200, top page right today 0.345, on its own date 0.810"),
    ("The majority of five is right 0.890 of the time against 0.868 for the top page alone",
     "s03_vote", "majority of the top  5 pages: right 0.890"),
    ("The majority of five is right 0.890 of the time against 0.868 for the top page alone",
     "s03_vote", "majority of the top  1 pages: right 0.868"),
    ("two pages say Lofentri and two say Torun", "s03_vote", "  Torun      Valley Herald"),
    ("One more copy site takes the majority of five from 0.890 to 0.828", "s04_copies",
     "1 more copy sites, 401 pages: majority of 5 right 0.828"),
    ("Counting each distinct text once brings the accuracy back to 0.932", "s04_copies",
     "one vote per distinct text, top 10: right 0.932"),
    ("each at a quality of 0.700", "s05_quality",
     "Mirror 0           quality 0.700  right 0.706 [0.589, 0.801]  group Fact Mirror"),
    ("lifts the majority from 0.825 to 0.932, weighting alone to 0.920, and both together to "
     "0.953", "s05_quality", "top 10, one vote a group : right 0.932"),
    ("lifts the majority from 0.825 to 0.932, weighting alone to 0.920, and both together to "
     "0.953", "s05_quality", "top 10, weighted, a group: right 0.953"),
    ("On the top five both together reach only 0.940", "s05_quality",
     "top  5, weighted, a group: right 0.940"),
    ("For 242 of the 800 questions", "s06_attribute",
     "citing the top hit    : 242 of 800 answers cite a page that does not say them"),
    ("Citing the best page that states the answer leaves none unsupported", "s06_attribute",
     "citing the best source:   0 of 800"),
    ("Paun Freight employs 2446 people and cites a page from 2024 that says 3068",
     "s06_attribute", "which says: Paun Freight employs 3068 people."),
    ("search gets 0.960 of the fixed facts and 0.287 of the changing ones", "s07_table",
     "202 questions about companies, changing facts: search 0.287, table 1.000"),
    ("The search for the companies of Viselhas returns three pages about the town", "s07_table",
     "search: ['Viselhas | Fact Mirror', 'Viselhas | Mirror 0', 'Viselhas | Mirror 1']"),
    ("The total for Undorfen comes out at 34\\,682 instead of 10\\,376", "s08_sql_wrong",
     "with the executives:  34682 (10 rows, 3 companies)"),
    ("every one of the 43 towns gets a wrong total", "s08_sql_wrong",
     "43 of 43 towns: a wrong total, 2.0 to 4.0 times the right one"),
    ("routed, 0.802 of the answers are right today, against 0.613 by search alone", "s09_route",
     "all 800: routed 0.802, search alone 0.613"),
    ("the towns' changing facts, at 0.258", "s09_route", "search changing: 198 questions, right 0.258"),
    ("ten pages, about 900 tokens, give 0.953", "s10_budget", "903  0.953"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(34682 / 10376, 1) == 3.3  # between the extremes of 2.0 and 4.0
    budget = (OUT / "s10_budget.txt").read_text(encoding="utf8")
    tokens = {int(a): int(b) for a, b in re.findall(r"^\s+(\d+)\s+[\d.]+\s+(\d+)", budget, re.M)}
    assert 1.9 < tokens[20] / tokens[10] < 2.1 and "twenty pages twice that for nothing" in TEX
    assert "150 questions whose answers are known" in TEX


def test_figure_data():
    rows = {int(r["copiers"]): r for r in csv.DictReader((FIG / "copies.csv").open())}
    assert rows[0]["majority"] == "0.890" and rows[1]["majority"] == "0.828"
    assert rows[2]["weighted"] == "0.953" and rows[2]["text"] == "0.932"
    assert all(rows[k]["weighted"] == "0.953" for k in range(5))
    assert float(rows[6]["weighted"]) < 0.953 and "until six copy sites crowd" in TEX
    assert int(rows[2]["pages"]) == 457
