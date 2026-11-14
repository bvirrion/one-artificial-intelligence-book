"""Exercise 3: forward chaining on 'flat overnight', round by round: which rules apply, which fire."""
from common import step

s = step("s05_rules.py")
facts = set(s["CASES"]["flat overnight"])
for n in range(1, 10):
    applies = [i + 1 for i, (p, c) in enumerate(s["RULES"]) if p <= facts]
    new = [(i + 1, c) for i, (p, c) in enumerate(s["RULES"]) if p <= facts and c not in facts]
    if not new:
        print(f"round {n}: rules that apply {applies}, none adds anything: stop")
        break
    print(f"round {n}: rules that apply {applies}, fire {[i for i, _ in new]}")
    facts |= {c for _, c in new}
