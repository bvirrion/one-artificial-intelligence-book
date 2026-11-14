import json

from feature import PROMPTS, as_model, case, stand_in  # STAND-IN: knobs printed in feature.py
from lab.harness import Decoding, Item, Suite, json_fields, run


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


HOT = SUITE.replace(decoding=Decoding(temperature=1.0))  # one sample per case, as before
for old, new in (("v1", "v3"), ("v1", "v2"), ("v1", "v1")):  # the last: no change at all
    verdicts = []
    for seed in range(10):
        verdict, diff = gate(run(HOT, as_model(old), seeds=(seed,)),
                             run(HOT, as_model(new), seeds=(10 + seed,)))
        verdicts.append(verdict)
        if new == "v3":
            print(f"v3, run {seed}: {verdict}  {diff.interval.fmt()}")
    print(f"{new} against {old} at temperature 1: "
          f"accepted in {verdicts.count('accept')} of 10 runs")
