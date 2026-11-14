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


DEMO = next(case(i)[:2] for i in range(200, 400) if case(i)[2] == "dozens"
            and extract(case(i)[0]) != case(i)[1])  # the note a manager tried
print(DEMO[0])
print("  v1 ->", extract(DEMO[0], "v1"))
print("  v2 ->", extract(DEMO[0], "v2"))
test_cases("v2", CASES + [DEMO])
print(f"prompt v2: {len(CASES) + 1} cases pass")
v1, v2 = run(SUITE, as_model("v1")), run(SUITE, as_model("v2"))
for res in (v1, v2):
    print(res.name, res.table(by="kind").replace("\n", "\n" + " " * 11))
print(v1.compare(v2).line())
