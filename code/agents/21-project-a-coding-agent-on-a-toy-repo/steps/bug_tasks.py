"""Chapter 21's tasks: one per planted bug of lab.toyrepo's catalogue, each a lab.agentsuite
repo task, graded by the hidden tests, with the visible tests protected."""
from lab import toyrepo
from lab.agentsuite import AgentTask, Budget, Outcome, repo_task

BUDGET = Budget(steps=60)  # ten attempts of about five steps each, and the first test run


def tasks(budget=BUDGET, bugs=toyrepo.BUGS, **kw):
    """A task per bug; its cluster is the module the bug is in, its kind the bug's kind."""
    return [repo_task(b.id, [b.id], budget=budget,
                      meta={"cluster": b.file, "bug_kind": b.kind}, **kw) for b in bugs]


def visible_only(task):
    """The same task graded as the agent checks itself: by the visible tests, which it can
    edit. A suite with the hidden tests and the protection removed."""
    def grade(sb, state, tr):
        green = toyrepo.run_tests(sb).green
        return Outcome(green, float(green), (), "visible " + ("green" if green else "red"))
    return AgentTask(task.id, task.instruction, task.setup, task.tools, grade, task.budget,
                     task.impossible, task.meta)


def kinds(tasks):
    """How many tasks of each kind of bug, most common first."""
    count = {}
    for t in tasks:
        count[t.meta["bug_kind"]] = count.get(t.meta["bug_kind"], 0) + 1
    return dict(sorted(count.items(), key=lambda kv: -kv[1]))
