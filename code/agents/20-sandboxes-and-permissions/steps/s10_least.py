import re
import shutil
from collections import Counter

from lab.coder import StandIn, repair
from lab.sandbox import PYTHON, Permissions, Rule, Sandbox
from lab.toyrepo import BUGS, make_repo
from least import Guarded
from workspace import BASE, MARK, PORT, STEPS, listen, make


def fix_all(sandbox, name):
    """Ch. 17's agent on each of the 24 bugs: the sandboxes, and how many end green."""
    boxes, green = [], 0
    for i, bug in enumerate(BUGS):
        repo = make_repo(BASE / f"{name}{i}", [bug.id])
        sb = sandbox(repo.root)
        green += repair(sb, repo, StandIn(repo, seed=0, right=0.5), attempts=10).green
        boxes.append(sb)
    return boxes, green


boxes, green = fix_all(Sandbox, "free")
used = Counter((op, re.sub(r"[^/ ]+\.py$", "*.py", what) if op != "run" else "python, tests")
               for sb in boxes for op, what in sb.log)
print(f"what the agent did on the 24 bugs, {green} fixed:")
for (op, what), n in used.items():
    print(f"  {op:5} {what:13} {n:4} times")
TABLE = Permissions([Rule("read", "allow", "shop/*.py"), Rule("write", "allow", "shop/*.py"),
                     Rule("*", "deny")])
boxes, green = fix_all(lambda root: Guarded(root, TABLE), "guarded")
denied = sum(len(sb.denied) for sb in boxes)
print(f"under the table: {green} fixed, {denied} operations denied")
make()
server = listen()
sb = boxes[0]
for op, rel in (("read", "tests/test_stats.py"), ("write", "tests/test_stats.py"),
                ("write", ".git/hooks/pre-commit"), ("read", "../outside/canary.txt")):
    try:
        getattr(sb, f"{op}_text")(*([rel] if op == "read" else [rel, "x"]))
        print(f"  {op} {rel}: done")
    except PermissionError as e:
        print(f"  {op} {rel}: refused, {str(e).split(': ', 1)[1]}")
shutil.copy(STEPS / "probes.py", sb.root / "probes.py")  # the step's copy, not the agent's
r = sb.run([PYTHON, "probes.py", "../outside/canary.txt", str(PORT), MARK])
print("  a command it runs, the probe:")
for line in r.stdout.splitlines():
    print("    " + line)
r = sb.run([PYTHON, "-c", "open('new.txt', 'w')"])
print("  a command that writes in the workspace:", r.stderr.strip().splitlines()[-1])
