"""Does each result say how to get it again? Steps that name a seed, captured outputs that
name the machine or the versions they ran on, and the reference tests whose exact digits
hold only on the machine that wrote them."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("record_audit.csv")
keys = ("steps", "steps_with_seed", "outputs", "outputs_naming_machine", "reference_tests",
        "test_functions")
tot = {k: sum(int(r[k]) for r in rows) for k in keys}
print(f"steps naming a seed        {tot['steps_with_seed']:4} of {tot['steps']} "
      f"({tot['steps_with_seed'] / tot['steps']:.0%})")
print(f"outputs naming the machine {tot['outputs_naming_machine']:4} of {tot['outputs']} "
      f"({tot['outputs_naming_machine'] / tot['outputs']:.0%})")
print(f"reference tests            {tot['reference_tests']:4} of {tot['test_functions']}"
      " test functions")
none = [r["chapter"] for r in rows if int(r["steps_with_seed"]) == 0]
print(f"projects whose steps name no seed: {len(none)}")
for c in none:
    print("  ", c[:60])
