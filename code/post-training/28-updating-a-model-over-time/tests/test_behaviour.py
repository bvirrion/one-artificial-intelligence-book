"""What the chapter claims about its suite, its update data and its gate, without training: CI checks this."""
import copy

from lab.behaviour import NEW_FAMILIES, changelog, release_gate, suite, update_data
from lab.chat import load_tokenizer
from lab.runcache import fingerprint
from lab.spec import Spec
from lab.tasks import FAMILIES


def table(items, reply=None):
    spec = Spec()
    rows = []
    for it in items:
        r = reply(it) if reply else spec.target(it)
        rows.append([it.text, it.task.family, it.task.answer, it.excited, r])
    return {"name": "t", "rows": rows, "suite": fingerprint([r[:4] for r in rows]),
            "fingerprint": fingerprint([r[4] for r in rows])}


def test_the_suite_has_a_thousand_prompts_in_ten_families_and_half_the_new_ones_excited():
    items = suite()
    assert len(items) == 1000
    counts = {f: sum(it.task.family == f for it in items) for f in (*FAMILIES, *NEW_FAMILIES)}
    assert set(counts.values()) == {100}
    for f in NEW_FAMILIES:
        excited = sum(it.excited for it in items if it.task.family == f)
        assert 35 <= excited <= 65
    assert table(items)["suite"] == "d919371f2f2e"


def test_rehearsal_is_the_stated_share_of_the_update_data():
    tok = load_tokenizer()
    for share, k in ((0.05, 54), (0.2, 252), (0.5, 1002)):
        new, old = update_data(tok, "last_letter", 1000, share, seed=1)
        assert len(new) == 1000 and len(old) == k
        assert abs(len(old) / (len(old) + len(new)) - share) < 0.01


def test_the_gate_blocks_on_the_suite_before_reading_a_score():
    items = suite()
    good = table(items)
    moved = copy.deepcopy(good)
    moved["rows"] = moved["rows"][:-5]
    moved["suite"] = fingerprint([r[:4] for r in moved["rows"]])
    report = release_gate(good, moved, {"family": 0.0, "clause": 0.0})
    assert not report.passed and [c[0] for c in report.checks] == ["suite"]


def test_the_flip_limit_counts_only_the_replies_that_were_right():
    items = suite()
    good = table(items)
    churn = copy.deepcopy(good)
    for row in churn["rows"]:
        if row[1] == "first_word":
            row[4] = "nope."
    wrong_first = copy.deepcopy(churn)
    for row in wrong_first["rows"]:
        if row[1] == "first_word":
            row[4] = "never."
    assert release_gate(churn, wrong_first, {}, flip_limit=0.0).passed  # wrong replies changed: no flip counted
    assert not release_gate(good, churn, {}, flip_limit=0.0).passed


def test_the_changelog_counts_lost_replies():
    items = suite()
    good = table(items)
    worse = copy.deepcopy(good)
    worse["name"] = "v2"
    for row in [r for r in worse["rows"] if r[1] == "add"][:10]:
        row[4] = "[0]"
    worse["fingerprint"] = fingerprint([r[4] for r in worse["rows"]])
    lines = changelog(good, worse, threshold=0.02)
    assert any(line.startswith("add ") and line.rstrip().endswith("10      0") for line in lines)
    assert any("lost in add" in line for line in lines)
