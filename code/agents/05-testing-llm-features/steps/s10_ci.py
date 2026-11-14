import json
import subprocess
import sys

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


def main(old, new):
    """The gate as CI runs it: the hand cases, then the suite; exit code 0 to merge."""
    try:
        test_cases(new, CASES)
    except AssertionError as err:
        print(f"hand cases fail under {new}: {err}")
        return 1
    verdict, diff = gate(run(SUITE, as_model(old)), run(SUITE, as_model(new)))
    print(f"gate {old} -> {new}: {verdict}  {diff.interval.fmt()}  n {diff.n}")
    return 0 if verdict == "accept" else 1


if __name__ == "__main__":
    if len(sys.argv) == 3:
        sys.exit(main(*sys.argv[1:]))
    for change in (("v4", "v5"), ("v4", "v6")):  # what CI would run on two pull requests
        done = subprocess.run([sys.executable, __file__, *change],
                              capture_output=True, text=True)
        print(f"$ python s10_ci.py {' '.join(change)}")
        print(done.stdout, end="")
        print(f"exit code {done.returncode}")
