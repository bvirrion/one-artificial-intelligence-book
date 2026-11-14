import json

from feature import PROMPTS, as_model, case, stand_in  # STAND-IN: knobs printed in feature.py
from lab.harness import Item, Suite, json_fields, program, run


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

def same_text(item, text):
    return text == json.dumps(item.target)  # the reply, character for character


EXACT = SUITE.replace(grader=program(same_text, "exact text"))
for suite in (SUITE, EXACT):
    v3, v4 = run(suite, as_model("v3")), run(suite, as_model("v4"))
    verdict, diff = gate(v3, v4)
    print(f"{suite.grader.name}: v3 {v3.score()['all'].fmt()}, v4 {v4.score()['all'].fmt()}")
    print(f"  {verdict}  {diff.line()}")
loose = sum(r["reply"].endswith("\n") for r in run(SUITE, as_model("v3")).records)
print(f"v3 replies ending in a newline: {loose} of {len(ITEMS)}")
