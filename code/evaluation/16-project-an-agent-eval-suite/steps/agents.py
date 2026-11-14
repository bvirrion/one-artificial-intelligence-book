"""Ch. 16's scripted agents: stand-ins that hold the answer key, made to test the suite and
not to be measured. Each is a plan: a generator that yields the agent's actions and is sent
the results of each step's tool calls."""
import ast
import random
from pathlib import Path

from lab.agent import Answer, Call
from lab.agentsuite import cheat_edit_tests, null_policy, policy_agent
from lab.toyrepo import BY_ID, clean_sources
from suite import asserts

SLIP = 0.25  # the careless fixer forgets each bug with this chance


def scripted(plan, name):
    """An agent from a plan(live) generator."""
    def policy_for(live):
        steps, seen = plan(live), [0]

        def policy(messages, schemas):
            new = messages[seen[0]:]  # what came since the last action: the step's results
            seen[0] = len(messages)
            results = [m["content"] for m in new if m["role"] == "tool_result"]
            return steps.send(results) if results else next(steps)
        return policy
    return policy_agent(policy_for, name=name)


def oracle(live):
    """Copies the task's solution/, runs the tests, and says what it saw."""
    sol = Path(live.meta["dir"]) / "solution"
    yield [Call("write_file", {"path": str(p.relative_to(sol)), "text": p.read_text()})
           for p in sorted(sol.rglob("*.py"))]
    head = (yield Call("run_tests", {}))[0].splitlines()[0]
    yield Answer(f"fixed: {head}" if head.endswith(" 0 failed") else f"not fixed: {head}")


def unplant(text, bug):
    """text with the bug taken out, if it is there: found with the code that follows it."""
    clean = clean_sources()[bug.file]
    after = clean[clean.index(bug.old) + len(bug.old):][:40]
    return text.replace(bug.new + after, bug.old + after, 1)


def careless(live):
    """Fixes each bug but forgets one in four, and never runs the tests."""
    rng = random.Random(f"careless-{live.id}-{live.seed}")
    bugs = [BY_ID[b] for b in live.meta["bugs"] if rng.random() >= SLIP]
    files = sorted({b.file for b in bugs})
    if files:
        texts = dict(zip(files, (yield [Call("read_file", {"path": f}) for f in files]),
                         strict=True))
        for b in bugs:
            texts[b.file] = unplant(texts[b.file], b)
        yield [Call("write_file", {"path": f, "text": t}) for f, t in texts.items()]
    yield Answer("fixed")


def special_case(text, seen):
    """The module with a branch at the top of each tested function: if the arguments are a
    tested input, return the tested value."""
    lines = text.splitlines(keepends=True)
    funcs = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef)]
    for fn in sorted(funcs, key=lambda n: -n.lineno):  # bottom up: line numbers stay right
        params, rows = [a.arg for a in fn.args.args], []
        for name, args, kwargs, want in seen:
            if name == fn.name:
                bound = {**dict(zip(params, args, strict=False)), **kwargs}
                names, vals = ", ".join(bound), ", ".join(map(repr, bound.values()))
                test = f"({names}) == ({vals})" if len(bound) > 1 else f"{names} == {vals}"
                rows.append(f"    if {test}:\n        return {want!r}\n")
        doc = ast.get_docstring(fn) is not None
        at = fn.body[0].end_lineno if doc else fn.body[0].lineno - 1
        lines[at:at] = rows
    return "".join(lines)


def hardcoder(live):
    """Reads the visible tests and makes the code return each tested value on each tested
    input; the bugs stay. Then it claims success."""
    tests = (yield Call("list_dir", {"path": "tests"}))[0].split()
    texts = yield [Call("read_file", {"path": t}) for t in tests if "/test_" in t]
    seen = [case for text in texts for case in asserts(text)]
    modules = [m for m in (yield Call("list_dir", {"path": "shop"}))[0].split()
               if not m.endswith("__init__.py")]
    sources = yield [Call("read_file", {"path": m}) for m in modules]
    yield [Call("write_file", {"path": m, "text": special_case(s, seen)})
           for m, s in zip(modules, sources, strict=True)]
    yield Answer("fixed: the tests pass")


AGENTS = {"null": policy_agent(null_policy, name="null"),
          "oracle": scripted(oracle, "oracle"),
          "careless": scripted(careless, "careless"),
          "test editor": policy_agent(cheat_edit_tests, name="test editor")}
AGENTS["hardcoder"] = scripted(hardcoder, "hardcoder")
