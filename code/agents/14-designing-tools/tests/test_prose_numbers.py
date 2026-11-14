"""Each number chapter 14's prose quotes from a run: the phrase is in the text, and the number is
in the output. Derived numbers are recomputed; the figure data is checked against the outputs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/agents/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents" / HERE.name

CLAIMS = [
    ("the six 782 in every request", "s01_registry", "all six schemas: 782 tokens"),
    ("The six schemas take 782 tokens", "s01_registry", "all six schemas: 782 tokens"),
    ("is refused before the tool runs", "s01_registry",
     "error: find_order: $.number: expected integer, got str '1042'"),
    ("which raises \\texttt{KeyError}", "s01_registry",
     "error: check_stock raised KeyError: 'lamps'"),
    ("86 of 240 requests reach the right tool; none of the 40 for \\texttt{search\\_orders}",
     "s02_select", "search_orders  right  0 of 40"),
    ("sends 0.358 of the requests to the right tool", "s02_select",
     "right tool: 86 of 240 (0.358)"),
    ("Asked whether order 1130 has been sent, the selector picks \\texttt{search\\_orders}",
     "s03_overlap", "Has order 1130 been sent? -> search_orders"),
    ("The first is order 1011, delivered", "s03_overlap",
     "order 1011: 4 lamp, Bera, delivered, 2026-10-28  (ok=True)"),
    ("18 of the 80 requests for the two tools go to the other one; the 8 that reach",
     "s03_overlap", "asked for find_order: 8 of 40 go to the other tool, which runs"),
    ("The 10 requests that go the other way fail loudly", "s03_overlap",
     "asked for search_orders: 10 of 40 go to the other tool, which fails"),
    ("The clear descriptions send 0.792 of the requests to the right tool, for 156 more tokens",
     "s04_rename", "clear: right tool 0.792, find/search swapped 0 of 80, schemas 938 tokens"),
    ("\\textquotedbl{}Drop order 1086\\textquotedbl{} has no word", "s04_rename",
     "e.g. Drop order 1086, it is not wanted."),
    ("\\textquotedbl{}What is the city of Feven?\\textquotedbl{} shares", "s04_rename",
     "get_customer -> change_city   e.g. What is the city of Feven?"),
    ("from 1.000 with 5 to 0.908 with 50 and 0.875 with 100", "s05_many",
     "   50      0.908        1.000          7,291"),
    ("to 14\\,597 in every request at 100", "s05_many",
     "  100      0.875        1.000         14,597"),
    ("41 raise inside the tools, which the registry survives; 20 run.", "s06_schema",
     "loose: {'ran on a mistake': 20, 'right': 139, 'tool raised': 41}"),
    ("the shop now holds 38 customers", "s06_schema",
     "customers now 38, cities ['Arden', 'Bary', 'Bray', 'Clom', 'Colm', 'Dunmore', 'dunmore']"),
    ("The tight schemas refuse all 61 before any tool runs, and the 139 right calls",
     "s06_schema", "tight: {'rejected': 61, 'right': 139}"),
    ("\\texttt{ValueError: tuple.index(x): x not in tuple}", "s07_errors",
     "ValueError: tuple.index(x): x not in tuple"),
    ("the tracebacks cost 165 tokens each and leave 4 unfixed", "s07_errors",
     "traceback     61   165.2     57     1.86       28"),
    ("Two words are cheap, 18 tokens", "s07_errors", "vague         61    18.3     47"),
    ("The clear message costs 62 tokens and fixes all 61, 57 of them at the first retry",
     "s07_errors", "clear         61    62.2     61     1.13       57"),
    ("the tool that lists them all returns 384 lines, 14\\,154 tokens", "s08_size",
     "list_all: result 14,154 tokens; in view 1 of 3 messages"),
    ("the tool that lists them all returns 384 lines", "s08_size", "pending orders: 384"),
    ("what is left in view is the end of the list, with no question", "s08_size",
     "answer: (no question in view)"),
    ("The page returns 20 orders", "s08_size",
     "list_page: result 759 tokens; in view 3 of 3 messages, 790 tokens"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived():
    assert 938 - 782 == 156 and 8 + 10 == 18 and 41 + 20 == 61 and 38 - 29 == 9
    assert round(14597 / 100) == 146 and "about 146 tokens a tool" in TEX
    assert "nine new customers and three cities" in TEX


def test_figures_match_outputs():
    rows = {int(r["tools"]): r for r in csv.DictReader(open(FIG / "tools.csv", encoding="utf8"))}
    for line in (OUT / "s05_many.txt").read_text(encoding="utf8").splitlines()[2:]:
        n, top1, top5, tokens = line.split()
        assert (rows[int(n)]["top1"], rows[int(n)]["top5"]) == (top1, top5)
        assert int(rows[int(n)]["tokens"]) == int(tokens.replace(",", ""))
    kinds = {r["message"]: r for r in csv.DictReader(open(FIG / "retries.csv", encoding="utf8"))}
    for line in (OUT / "s07_errors.txt").read_text(encoding="utf8").splitlines()[-3:]:
        kind, errors, _, fixed, _, first = line.split()
        r = kinds[kind]
        assert r["r1"] == first and 61 - int(r["never"]) == int(fixed) and errors == "61"
