"""Behaviour of chapter 26's helpers, with no model: the customer's documents are seeded and
drawn with its mix; each kind of its own is what the chapter says; the customer answers only
what it is asked; the criteria are fingerprinted and judged on a Wilson interval; and a
manifest, alone, is split into its lines."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))
from criteria import AGREED, fingerprint, judge, verdict  # noqa: E402
from customer import ANSWERS, DEMO, MIX, ask, demo, week  # noqa: E402
from docs import FIELDS, label  # noqa: E402
from fixed import lines  # noqa: E402
from kinds import OWN, documents, write  # noqa: E402


def test_documents_are_seeded_and_follow_the_mix():
    assert documents(30, MIX, "t") == documents(30, MIX, "t")
    assert documents(30, MIX, "t") != documents(30, MIX, "u")
    assert abs(sum(MIX.values()) - 1) < 1e-9 and set(OWN) < set(MIX)
    counts = {k: 0 for k in MIX}
    for _, _, kind in week():
        counts[kind] += 1
    assert counts["email"] == 203 and counts["us_label"] == 24 and sum(counts.values()) == 1000


def test_the_demo_is_twenty_of_the_three_kinds():
    docs = demo()
    assert len(docs) == 20 and {k for _, _, k in docs} == set(DEMO)


def test_each_kind_of_its_own():
    for i in range(40):
        r = label(random.Random(i))
        y, m, d = (int(x) for x in r["date"].split("-"))
        assert len(write(r, "manifest", random.Random(i)).split("\n")) == 2
        pounds = write(r, "pounds", random.Random(i))
        assert f"{round(r['weight'] * 2.20462)} lb" in pounds and f"{r['weight']} kg" not in pounds
        assert f"{m:02d}.{d:02d}.{y}" in write(r, "us_label", random.Random(i))
        reply = write(r, "reply", random.Random(i))
        assert reply.startswith("Re: SH-") and r["shipment"] in reply.split("\n")[1]


def test_the_customer_volunteers_nothing():
    assert ask("Is there anything else we should know?") == ("Not that I know of.", (), None)
    assert ask("What documents do you receive?")[1] == DEMO
    found = set()
    for _, kinds_, _ in ANSWERS.values():
        found |= set(kinds_)
    assert found == set(MIX)  # every kind, but only to the right questions


def test_verdicts_on_the_wilson_interval():
    assert verdict([1] * 16, 0.80)[0] == "met" and verdict([1] * 15, 0.80)[0] == "open"
    assert verdict([0], 0.80)[0] == "missed" and verdict([], 0.80) == ("no data", None)
    assert verdict([1] * 5, 1.00, interval=False)[0] == "met"
    assert verdict([1] * 5, 1.00)[0] == "open"


def test_criteria_are_fingerprinted_and_judged_by_kind():
    assert fingerprint(AGREED) == "0c0254e78490"
    assert fingerprint({**AGREED, "all": ("straight", 0.85)}) != fingerprint(AGREED)
    graded = [("email", 1, 1)] * 20 + [("chat", 0, 0)] * 10
    rows = {r[0]: r for r in judge(graded)}
    assert len(rows) == 2 + len(MIX)
    assert rows["email"][3:5] == (20, "met") and rows["chat"][3:5] == (10, "missed")
    assert rows["fax"][4] == "no data" and rows["all"][3] == 30


def test_only_a_manifest_is_split():
    for text, r, kind in week(200):
        parts = lines(text)
        assert len(parts) == (2 if kind == "manifest" else 1)
        if kind == "manifest":
            assert r["shipment"] in parts[0]
    assert len(FIELDS) == 8
