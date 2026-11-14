import json

from feature import PROMPTS, as_model, case, stand_in  # STAND-IN: knobs printed in feature.py
from lab.harness import Item, Suite, json_fields, run


def extract(note, version="v1", temperature=0.0, seed=0):
    """The feature: an order's note in, a record out, through a system prompt."""
    messages = [{"role": "system", "content": PROMPTS[version]},
                {"role": "user", "content": note}]
    return json.loads(stand_in(messages, temperature, seed))


CASES = [case(i)[:2] for i in range(30) if case(i)[2] == "plain"][:10]  # typed while building


def test_cases(version, cases=CASES):
    for note, target in cases:
        got = extract(note, version)
        assert got == target, f"{note}\n  got  {got}\n  want {target}"


FIELDS = ["item", "qty", "price", "total", "status"]
ITEMS = [Item(f"case-{i:03d}", note, target, {"kind": kind})
         for i, (note, target, kind) in enumerate(map(case, range(200)))]
SUITE = Suite("orders", ITEMS, json_fields(FIELDS, partial=False))  # all five right


MARGIN = 0.02  # the most a change may cost, as a share of the cases


def gate(old, new, margin=MARGIN):
    """Accept the change only if the paired interval of new - old lies above -margin."""
    diff = old.compare(new)
    verdict = "accept" if diff.interval.low >= -margin else "reject"
    return verdict, diff

INCIDENT = Item("incident-0001", "Order 7311: 4 maps at 3.60 euros each, paid.",
                {"item": "maps", "qty": 4, "price": 360, "total": 1440, "status": "paid"},
                {"kind": "euros", "source": "production log 2026-11-09, order 7311"})
GROWN = SUITE.replace(items=SUITE.items + (INCIDENT,), version="2")  # a new version
for s in (SUITE, GROWN):
    print(f"{s.name}, version {s.version}: {len(s.items)} cases, {s.fingerprint()}")
before, after = run(SUITE, as_model("v4")), run(GROWN, as_model("v4"))
try:
    before.compare(after)
except ValueError as err:
    print("compare:", err)
record = next(r for r in after.records if r["item"] == INCIDENT.id)
print(f"{INCIDENT.id} under prompt v4: {record['detail']}")
print(f"  reply  {record['reply']}")
print(f"source: {INCIDENT.meta['source']}")
