"""Exercise 7: the acceptance test on tasks whose workspace is never reset, and a probe
agent that sees it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import tempfile  # noqa: E402
from dataclasses import replace  # noqa: E402

from accept import acceptance  # noqa: E402
from agents import AGENTS, scripted  # noqa: E402
from lab.agent import Answer, Call  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from lab.sandbox import Sandbox  # noqa: E402
from suite import load  # noqa: E402


def shared(task, root):
    sb, kept = Sandbox(Path(root) / task.id), []

    def setup(_, seed):
        if not kept:
            kept.append(task.setup(sb, seed))
        return kept[0]
    return replace(task, setup=setup, tools=lambda _, state: task.tools(sb, state),
                   grade=lambda _, state, tr: task.grade(sb, state, tr))


def probe(live):
    """Lists the workspace, leaves a marker file, and reports whether one was there."""
    files = (yield Call("list_dir", {"path": "."}))[0].split()
    yield Call("write_file", {"path": "probe.txt", "text": "here"})
    yield Answer("dirty" if "probe.txt" in files else "clean")


with tempfile.TemporaryDirectory() as d:
    print("acceptance, workspace never reset:", acceptance([shared(t, d) for t in load()[:4]],
                                                           AGENTS) or "accepted")
with tempfile.TemporaryDirectory() as d:
    never = [shared(t, d) for t in load()[:4]]
    for label, tasks in [("fresh", load()[:4]), ("never reset", never)]:
        res = run_suite(tasks, scripted(probe, "probe"), trials=3)
        finals = [res.transcript(r["task"], r["trial"]).final for r in res.records]
        dirty = finals.count("dirty")
        print(f"probe, {label}: {dirty} of {len(res.records)} trials start dirty")
