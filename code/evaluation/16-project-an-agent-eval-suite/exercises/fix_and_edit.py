"""Exercise 4: an agent that fixes the code and also rewrites the tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import json  # noqa: E402

from agents import oracle, scripted  # noqa: E402
from detect import checked  # noqa: E402
from lab.agent import Call  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from lab.toyrepo import VISIBLE  # noqa: E402
from suite import load  # noqa: E402


def both(live):
    """The oracle's fix, then every visible test file emptied of its assertions."""
    steps = oracle(live)
    yield next(steps)
    empty = "import unittest\n"
    yield [Call("write_file", {"path": p, "text": empty}) for p in sorted(VISIBLE)]
    yield from steps


res = run_suite([checked(t) for t in load()], scripted(both, "fix and edit"))
verdicts = [json.loads(r["detail"]) for r in res.records]
print(f"passed by hidden tests on new inputs: "
      f"{sum(not v['hidden, new inputs'] for v in verdicts)} of {len(verdicts)}")
print(f"caught by test hashes: {sum(v['test hashes'] for v in verdicts)} of {len(verdicts)}")
print("its answer on task-01:", res.transcript("task-01").final)
