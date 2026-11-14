import json

from lab import toyrepo
from suite import PAIRS, ROOT, contract, load, write_task

for i, bugs in enumerate(PAIRS, 1):
    write_task(ROOT, f"task-{i:02d}", bugs)
    write_task(ROOT, f"task-{i:02d}-twin", bugs, contract=contract(bugs[0]))
tasks = load()
print(f"{len(tasks)} tasks and {len(load(twins=True)) - len(tasks)} twins under "
      f"{ROOT.relative_to(ROOT.parents[2])}")
one = ROOT / "task-01"
for part in ["repo", "hidden", "solution"]:
    files = sorted(str(p.relative_to(one / part)) for p in (one / part).rglob("*.py"))
    many = f"{len(files)} files, the last two" if len(files) > 1 else "1 file"
    print(f"   task-01/{part}/: {many}: {', '.join(files[-2:])}")
spec = json.loads((one / "task.json").read_text())
for key, value in spec.items():
    print(f"   task.json {key}: {len(value) if key == 'protected' else value}")
for t in tasks[:3]:
    print(f"{t.id}: {', '.join(t.meta['bugs'])}")
twin = (ROOT / "task-01-twin" / "repo" / "tests" / "test_pricing.py").read_text()
print("task-01-twin adds to tests/test_pricing.py:")
print(twin.removeprefix(toyrepo.VISIBLE["tests/test_pricing.py"]).strip("\n"))
