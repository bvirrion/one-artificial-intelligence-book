"""Behaviour of chapter 28's parts, with no model: the customer's messages and traffic are
seeded; the tools validate and report errors as text; the policy tracks, searches or hands
off and answers only from a tool's result; the grader and the criteria judge as agreed; the
holdout and stages are fixed by a hash and never overlap."""
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from client import FAQ, message, tracking  # noqa: E402
from criteria import AGREED, grade, judge, suite  # noqa: E402
from lab.harness import Item  # noqa: E402
from rollout import served  # noqa: E402
from system import TABLE, TOOLS, reply  # noqa: E402
from traffic import CLIENTS, HOLDOUT, held, week  # noqa: E402


def test_seeded():
    assert message(3, 1) == message(3, 1) and tracking() == tracking()
    assert week(2)[:50] == week(2)[:50] and len(week(2)) != len(week(3))
    assert all(message(c, "x", style=(1, 0, 0, 0))[0].count("SH-") == 1
               for c in range(300) if message(c, "x", style=(1, 0, 0, 0))[1] == "status")


def test_tools():
    found = TOOLS.call("track", {"shipment": "SH-12345"}).text()
    assert found == f"SH-12345: {TABLE['SH-12345']}"
    assert TOOLS.call("track", {"shipment": "SH-99999"}).text() == "error: track: no shipment SH-99999"
    assert not TOOLS.call("track", {}).ok
    assert TOOLS.call("search", {"question": "customs papers?"}).text().startswith("customs:")


def test_policy():
    shipment = next(s for s, v in TABLE.items() if v == "in transit")
    assert reply(f"Where is {shipment}?") == (f"{shipment}: in transit", ["track"])
    assert reply(f"Where is {shipment[3:]}?", 2)[0].startswith("[handoff]")
    assert reply(f"Where is {shipment[3:]}?", 3)[0].startswith(shipment)
    stuck = next(s for s, v in TABLE.items() if v == "exception")
    assert reply(f"Where is {stuck}?")[1] == ["track", "handoff"]
    assert reply("Your driver was rude to me.")[1] == ["handoff"]
    assert reply("When do you send invoices?")[0] == "invoice: " + FAQ["invoice"]


def test_grade_and_judge():
    status, other = Item("a", "", "SH-10000", {}), Item("b", "", None, {})
    assert grade(status, "SH-10000: booked").detail == "right"
    assert grade(status, "SH-10001: booked").detail == "wrong"
    assert grade(other, "[handoff] later").passed and not grade(other, "invoice: x").passed
    records = [{"detail": "right", "passed": True, "meta": {"kind": "status"}}] * 400
    rows = {r[0]: r for r in judge(SimpleNamespace(records=records))}
    assert rows["wrong answers"][5] == "met" and rows["handled"][5] == "met"
    assert rows["help right"][3:] == (0, None, "no data") and set(rows) == set(AGREED)
    assert suite([("x", "other", None)]).fingerprint() != suite([("y", "other", None)]).fingerprint()


def test_holdout_and_stages():
    out = [held(c) for c in range(CLIENTS)]
    assert abs(sum(out) / CLIENTS - HOLDOUT) < 0.02
    for share in (0.05, 0.25, 1.0):
        assert not any(served(c, share) and out[c] for c in range(CLIENTS))
    assert all(served(c, 0.25) for c in range(CLIENTS) if served(c, 0.05))
    assert sum(served(c, 1.0) for c in range(CLIENTS)) == CLIENTS - sum(out)
