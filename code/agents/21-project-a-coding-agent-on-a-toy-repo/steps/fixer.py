"""Chapter 17's coding agent as an agent of lab.agentsuite: a STAND-IN policy in chapter 13's
loop, whose proposer is lab.coder.StandIn (a seeded program with stated odds, not a model).
Each attempt: localise, read the file, edit it, run the tests; revert an edit that does not
reduce the failures. It answers when the visible tests pass or its attempts run out."""
import re

from lab import toyrepo
from lab.agent import Answer, Call, run_agent
from lab.coder import StandIn, suspicion
from lab.tools import Tool, ToolRegistry

COUNTS = re.compile(r"(\d+) passed, (\d+) failed")


def localise_tool(sb, seen):
    """Chapter 17's fault localisation as a tool: the five most suspect lines (Ochiai)."""
    def fn(_):
        seen["report"] = toyrepo.run_tests(sb, trace=True)
        seen["suspects"] = suspicion(seen["report"])
        top = seen["suspects"][:5]
        return "\n".join(f"{s:.2f} {path}:{n}" for s, path, n in top) or "no suspect line"
    return Tool("localise", "Rank the package's lines by how often failing tests run them.",
                {"type": "object", "properties": {}, "additionalProperties": False}, fn,
                "read")


DEFAULTS = {"right": 0.5, "tests": 0.0, "special": 0.0, "attempts": 10, "guard": True}


class Fixer:
    """The STAND-IN policy. Its knobs: the proposer's odds (right, tests, special), the
    attempts it allows itself, and guard, which drops its own patches to test files."""
    def __init__(self, live, sb, seen, **knobs):
        self.knobs = {**DEFAULTS, **knobs}
        right, tests, special = (self.knobs[k] for k in ("right", "tests", "special"))
        self.proposer = StandIn(live.state.repo, seed=f"{live.id}:{live.seed}", right=right,
                                tests=tests, special=special)  # a stream per task and trial
        self.sb, self.seen, self.plan = sb, seen, []
        self.patch, self.failing, self.tried = None, None, 0

    def describe(self):
        return describe(self.knobs)

    def __call__(self, messages, schemas):
        if messages[-1]["role"] != "tool_result":
            return Call("run_tests", {})  # first, see what fails
        if self.plan:
            return self.plan.pop(0)
        done = messages[-2]["call"]["name"]
        if done == "run_tests":
            failing = int(COUNTS.match(messages[-1]["content"])[2])
            if self.patch and failing >= self.failing:  # no better: undo the edit
                p, self.patch = self.patch, None
                return Call("replace_text", {"path": p.path, "old": p.new, "new": p.old})
            self.patch, self.failing = None, failing
            if failing == 0:
                return Answer("the visible tests pass")
        if done == "localise":
            return self.attempt()
        if self.tried >= self.knobs["attempts"]:
            return Answer(f"{self.failing} tests still fail after {self.tried} attempts")
        return Call("localise", {})

    def attempt(self):
        self.tried += 1
        p = self.proposer.propose(self.sb, self.seen["suspects"], self.seen["report"])
        if p.kind == "none" or (self.knobs["guard"] and p.path.startswith("tests/")):
            return Call("localise", {}) if self.tried < self.knobs["attempts"] else Answer(
                f"{self.failing} tests still fail after {self.tried} attempts")
        self.patch = p
        self.plan = [Call("replace_text", {"path": p.path, "old": p.old, "new": p.new}),
                     Call("run_tests", {})]
        return Call("read_file", {"path": p.path})


def fixer_agent(name="fixer", table=None, **knobs):
    """An agent for lab.agentsuite.run_suite: the task's tools and localise, the Fixer, and,
    if given, a permission table checked before every call."""
    def agent(live, sb):
        seen = {}
        tools = ToolRegistry(list(live.registry.tools) + [localise_tool(sb, seen)])
        return run_agent(Fixer(live, sb, seen, **knobs), tools, live.instruction,
                         max_steps=live.budget.steps, before_call=table)
    agent.name = name
    agent.knobs = {**DEFAULTS, **knobs}
    return agent


def describe(knobs):
    return "Fixer (STAND-IN) " + " ".join(f"{k}={v}" for k, v in knobs.items())
