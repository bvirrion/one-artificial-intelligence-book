"""Exercise 7: learn the table from what the agent did on the bugs of three files, then
hold it to the bugs of the other two; once with the exact paths it touched, once with each
file name widened to *.py."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.coder import StandIn, repair  # noqa: E402
from lab.sandbox import Permissions, Rule, Sandbox  # noqa: E402
from lab.toyrepo import BUGS, make_repo  # noqa: E402
from least import Guarded  # noqa: E402
from workspace import BASE  # noqa: E402


def fix(bugs, sandbox, name):
    boxes, green = [], 0
    for i, bug in enumerate(bugs):
        repo = make_repo(BASE / f"{name}{i}", [bug.id])
        sb = sandbox(repo.root)
        try:
            green += repair(sb, repo, StandIn(repo, seed=0, right=0.5), attempts=10).green
        except PermissionError:  # the agent stops at the first operation the table refuses
            pass
        boxes.append(sb)
    return boxes, green


learn, hold = BUGS[:14], BUGS[14:]  # pricing, inventory, dates; text, stats
boxes, green = fix(learn, Sandbox, "learn")
seen = {(op, what) for sb in boxes for op, what in sb.log if op != "run"}
print(f"learnt on {len(learn)} bugs ({green} fixed): {len(seen)} distinct reads and writes")
for op, what in sorted(seen):
    print(f"  {op:5} {what}")
for name, widen in (("exact paths", lambda p: p), ("*.py", lambda p: re.sub(r"[^/]+\.py$",
                                                                              "*.py", p))):
    rules = sorted({(op, widen(what)) for op, what in seen})
    table = Permissions([Rule(op, "allow", what) for op, what in rules] + [Rule("*", "deny")])
    boxes, green = fix(hold, lambda root, t=table: Guarded(root, t), name.split()[0])
    denied = [d for sb in boxes for d in sb.denied]
    print(f"  {name:11}: {len(rules):2} rules; on the other {len(hold)}: {green} fixed, "
          f"{len(denied)} denied, e.g. {denied[0] if denied else '-'}")
_, green = fix(hold, Sandbox, "free")
print(f"  no table   : on the other {len(hold)}: {green} fixed")
