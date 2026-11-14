import tempfile
from pathlib import Path

from accept import acceptance
from agents import AGENTS
from fuzz import every_mutant
from lab import toyrepo
from lab.agent import Transcript
from lab.agentsuite import check_suite
from lab.sandbox import Sandbox
from suite import load

print("lab check_suite, 12 tasks and 12 twins:",
      check_suite(load(twins=True)) or "no problems")
print("our acceptance test, 12 tasks:", acceptance(load(), AGENTS) or "accepted")

task, clean, paid = load()[0], toyrepo.clean_sources(), []
with tempfile.TemporaryDirectory() as d:
    sb = Sandbox(Path(d) / "work")
    state = task.setup(sb, 0)
    for name, text in clean.items():  # the right reply: every module as it should be
        sb.write_text(name, text)
    mutants = list(every_mutant())
    for at, change, line, text in mutants:
        name = "shop/" + at.split(":")[0]
        sb.write_text(name, text)
        if task.grade(sb, state, Transcript("")).passed:
            paid.append((at, change, line, toyrepo.run_tests(sb).green))
        sb.write_text(name, clean[name])
print(f"grader fuzzing: {len(mutants)} mutants of the right reply, {len(paid)} paid in full"
      " (* the visible tests fail):")
for at, change, line, visible in paid:
    short = line if len(line) <= 44 else line[:44].rsplit(" ", 1)[0]
    print(f"   {' ' if visible else '*'} {at:<19}{change:<13}in {short}")
