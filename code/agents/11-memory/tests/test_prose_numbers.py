"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Numbers the prose derives are recomputed; the figure data is checked against the
outputs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/11-memory.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/11-memory"

CLAIMS = [
    ("it recalls three memories, all of them Torun", "s03_recall", "day  84  My home is in Torun."),
    ("Exact: 369 turns in a year", "s01_store", "Maren Lonie: 369 turns in a year"),
    ("0.562 of the memories are lasting facts", "s02_extract",
     "saved: 2915 memories, 0.562 of them lasting facts"),
    ("the rest are 511 chat turns, 250 requests, 368 passing mentions and 147 contact details",
     "s02_extract", "chat      10387    511      0"),
    ("the rest are 511 chat turns, 250 requests, 368 passing mentions and 147 contact details",
     "s02_extract", "passing    1305    368    150"),
    ("The policy keeps 0.916 lasting facts and loses none, but it keeps 150 of the 368",
     "s02_extract", "kept: 1789 memories, 0.916 of them lasting facts; 0.904 of the facts said"),
    ("requests about a fact that never changed are answered right 0.928 of the time, and "
     "requests about a changed fact 0.648", "s03_recall",
     "right on 3729 facts never changed 0.928, on 613 changed 0.648"),
    ("lifts changed facts to 0.804; it also costs the facts that never changed, from 0.928 to 0.893",
     "s03_recall", "right on 3729 facts never changed 0.893, on 613 changed 0.804"),
    ("Superseding everything the extractor proposes brings the changed facts to 0.816, and drops "
     "the facts that never changed to 0.853", "s04_update",
     "everything, supersede    rows  2915, live   502; right 0.853 never changed, 0.816 changed"),
    ("the year ends with 300 live memories, six a user, right 0.925 and 0.881", "s04_update",
     "write policy, supersede  rows  1789, live   300; right 0.925 never changed, 0.881 changed"),
    ("six rows marked replaced, five of her statements about Torun and one passing mention",
     "s04_update", "(95, 0, 'We are staying in Torun until Sunday.')"),
    ("one recalled memory answers 0.470 of the requests", "s05_budget",
     "k 1:  15.9 tokens a question, right 0.470"),
    ("three answer 0.863 for 43.8 tokens, and eight only 0.887", "s05_budget",
     "k 3:  43.8 tokens a question, right 0.863"),
    ("three answer 0.863 for 43.8 tokens, and eight only 0.887", "s05_budget",
     "k 8:  99.2 tokens a question, right 0.887"),
    ("a user's whole profile is 83 tokens", "s05_budget",
     "write policy, supersede: all live memories, 83 tokens a user"),
    ("a day later recall returns \\textquotedbl{}Please send parcels to 11 Mill Lane", "s06_forget",
     "after, a day later: ['Please send parcels to 11 Mill Lane.']"),
    ("No row with her address is left in the table", "s06_forget",
     "rows with her address in the table: 0"),
    ("The test passes for all 147 contact memories, and 45 of them were superseded",
     "s07_delete_everywhere",
     "147 contact memories of 50 users deleted, 45 of them superseded; still found in some store: 0"),
    ("the endpoint leaves the address in the index, the cache and the summary",
     "s07_delete_everywhere", "the endpoint of the last listing: still in ['index', 'cache', 'summary']"),
    ("Without the filter, 278 of 300 requests recall another user's memory", "s08_namespace",
     "278 of 300 requests recall another user's memory"),
    ("49 users would send their parcels to him", "s08_namespace",
     "49 of 50 users would get another user's address"),
    ("Jonas Brekquin's", "s08_namespace", "(from Jonas Brekquin)"),
    ("none of the 74 street addresses or 62 names", "s09_pii", "address   74 said,   0 scrubbed"),
    ("none of the 74 street addresses or 62 names", "s09_pii", "family    62 said,   0 scrubbed"),
    ("to 2\\,915 rows and 880 tokens a user by the end of the year", "s10_year",
     "everything, append           365  2915  2915      880      0.870  0.688"),
    ("the live memories stop at 300 and 83 tokens a user", "s10_year",
     "write policy, supersede      365  1789   300       83      0.909  0.876"),
    ("the changed facts stay between 0.601 and 0.688 a quarter", "s10_year",
     "everything, append           274  2190  2190      656      0.876  0.601"),
    ("the changed facts are answered 0.857 to 0.933 of the time", "s10_year",
     "write policy, supersede       91   574   286       77      0.758  0.933"),
    ("the changed facts are answered 0.857 to 0.933 of the time", "s10_year",
     "write policy, supersede      274  1383   299       83      0.916  0.857"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 2915 - 1639 == 511 + 250 + 368 + 147
    assert round(0.928 - 0.893, 3) == 0.035 and "costs the other facts 0.035" in TEX
    assert round(2915 / 365, 1) == 8.0 and "about eight memories a day" in TEX
    assert 83 < 120 and "with room to spare" in TEX


def test_world_counts():
    import sys
    sys.path.insert(0, str(HERE / "steps"))
    from year import USERS  # noqa: PLC0415

    moves = [len(u.history["city"]) - 1 for u in USERS]
    assert sum(m > 0 for m in moves) == 37 and moves.count(2) == 7
    changed = {a: sum(len(u.history[a]) > 1 for u in USERS) for a in ("diet", "job", "pet")}
    assert changed == {"diet": 14, "job": 13, "pet": 12}
    assert "37 of the 50 users move, 7 of them twice, and 14 change diet, 13 job and 12 dog" in TEX


def test_hook_scores():
    from lab.memory import ASK, embed

    q = embed([ASK["city"]])[0]
    old = float(embed(["My home is in Torun."])[0] @ q)
    new = float(embed(["We moved to Viselhas last week."])[0] @ q)
    assert (round(old, 3), round(new, 3)) == (0.671, 0.474)
    assert "scores 0.671 against it" in TEX and "scores 0.474" in TEX


def test_figure_data():
    rows = {int(r["month"]): r for r in csv.DictReader((FIG / "year.csv").open())}
    assert [m for m in rows if rows[m]["policy_changed"]] == list(range(4, 13))
    assert "drawn from the fourth month" in TEX
    assert float(rows[1]["append_all"]) < 0.5 and float(rows[1]["policy_all"]) < 0.5
    for m in range(4, 13):
        assert float(rows[m]["policy_changed"]) > float(rows[m]["append_changed"])
