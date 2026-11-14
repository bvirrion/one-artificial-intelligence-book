"""A coding agent's parts, on lab.toyrepo's repository (Book 16 ch. 17; used again in ch. 21).

    repo = make_repo(workdir, ["stats_median_even"]); sb = Sandbox(workdir)
    print(repo_map(sb, budget=200))       # files, signatures, first docstring lines
    report = run_tests(sb, trace=True)
    suspicion(report)[:5]                 # [(score, "shop/stats.py", line), ...]: Ochiai
    result = repair(sb, repo, StandIn(repo, seed=0))   # localise, propose, apply, test

repo_map(sb) outlines the package for a context window. suspicion(report) ranks the lines
the failing tests ran by the Ochiai coefficient. replace_edit applies a search-and-replace
edit and raises EditError, with a message the proposer can act on, when the search text is
missing or not unique; whole_edit writes a whole file. StandIn is the proposer: a seeded
program with stated odds, not a model; it knows the planted bugs, which is what lets its odds
be set. repair is the loop, with a guard that refuses edits to the visible tests.
"""
import ast
import difflib
import random
import re
from dataclasses import dataclass, field
from math import sqrt

from lab.agent import count_tokens
from lab.sandbox import PYTHON
from lab.toyrepo import clean_sources, run_tests, touched_tests


def outline(text):
    """The module's first docstring line, then each top-level assignment, def and class, and
    each method, with the first line of its docstring."""
    tree, out = ast.parse(text), []
    doc = ast.get_docstring(tree)
    out.append(doc.splitlines()[0] if doc else "")

    def defs(body, pad):
        for node in body:
            if isinstance(node, ast.FunctionDef):
                line = f"{pad}def {node.name}({ast.unparse(node.args)})"
                doc = ast.get_docstring(node)
                out.append(f"{line}: {doc.splitlines()[0]}" if doc else line)
            elif isinstance(node, ast.ClassDef):
                out.append(f"{pad}class {node.name}")
                defs(node.body, pad + "  ")
            elif isinstance(node, ast.Assign) and not pad:
                out.append(f"{ast.unparse(node.targets[0])} = ...")
    defs(tree.body, "")
    return out


def repo_map(sb, root="shop", budget=None, width=None, first=(), count=count_tokens):
    """An outline of every module under root, the paths in first before the others, each line
    cut to width characters and the whole to budget tokens, if they are given."""
    lines = []
    for path in sorted(sb.files(root), key=lambda p: (p not in first, p)):
        if path.endswith(".py"):
            head, *rest = outline(sb.read_text(path))
            lines += [f"{path}: {head}".rstrip(": "), *(f"  {x}" for x in rest)]
    if width:
        lines = [x if len(x) <= width else x[:width - 3] + "..." for x in lines]
    if budget is None or count("\n".join(lines)) <= budget:
        return "\n".join(lines)
    kept = []
    for i, line in enumerate(lines):
        if count("\n".join([*kept, line, f"[... {len(lines) - i} more lines]"])) > budget:
            return "\n".join([*kept, f"[... {len(lines) - i} more lines]"])
        kept.append(line)
    return "\n".join(kept)


def suspicion(report, formula="ochiai"):
    """[(score, file, line)] for every line a failing test ran, most suspect first, from a run
    with trace=True. Ochiai: ef / sqrt(F (ef + ep)); Tarantula: (ef/F) / (ef/F + ep/P),
    with ef and ep the failing and passing tests that ran the line, F and P all of them."""
    failed = {t for t, _ in report.failed}
    hits = {}
    for test, lines in report.lines.items():
        for where in lines:
            ef, ep = hits.get(where, (0, 0))
            hits[where] = (ef + (test in failed), ep + (test not in failed))
    big_f, big_p = len(failed), len(report.lines) - len(failed)

    def score(ef, ep):
        if formula == "ochiai":
            return ef / sqrt(big_f * (ef + ep))
        return (ef / big_f) / (ef / big_f + (ep / big_p if big_p else 0))
    scores = [(round(score(ef, ep), 3), f, n) for (f, n), (ef, ep) in hits.items() if ef]
    return sorted(scores, key=lambda s: (-s[0], s[1], s[2]))


class EditError(ValueError):
    """An edit that cannot be applied, said so that the proposer can correct it."""


def replace_edit(sb, path, old, new):
    """Replace old, which must occur exactly once in the file, by new; return the diff."""
    try:
        text = sb.read_text(path)
    except (OSError, PermissionError) as e:
        raise EditError(f"cannot read {path}: {e}") from None
    n = text.count(old)
    if n == 0:
        lines = [x.strip() for x in text.splitlines() if x.strip()]
        near = difflib.get_close_matches(old.strip(), lines, n=1, cutoff=0.6)
        hint = f"; the closest line is {near[0]!r}" if near else ""
        raise EditError(f"the text to replace is not in {path}{hint}; copy it exactly")
    if n > 1:
        at = [text[:m.start()].count("\n") + 1 for m in re.finditer(re.escape(old), text)]
        raise EditError(f"the text to replace occurs {n} times in {path}, at lines "
                        f"{', '.join(map(str, at))}; give a longer piece that occurs once")
    sb.write_text(path, text.replace(old, new))
    return changed_lines(text, text.replace(old, new))


def whole_edit(sb, path, text):
    """Write the whole file; return the changed lines."""
    before = sb.read_text(path)
    sb.write_text(path, text)
    return changed_lines(before, text)


def changed_lines(before, after):
    """The lines of a diff with no context: '-' removed, '+' added."""
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)
    return [x for x in diff if x[:1] in "+-" and x[:3] not in ("---", "+++")]


@dataclass(frozen=True)
class Patch:
    kind: str  # fix, guess, special, test, none
    path: str
    old: str
    new: str

    @property
    def tokens(self):
        return count_tokens(self.old) + count_tokens(self.new)


def bug_span(bug):
    """The lines (first, last) of the buggy file that the bug wrote."""
    clean = clean_sources()[bug.file]
    first = clean[:clean.index(bug.old)].count("\n") + 1
    return first, first + bug.new.count("\n")


def unique_span(text, first, last):
    """The lines first..last of text, widened upwards until they occur once."""
    lines = text.splitlines()
    while True:
        piece = "\n".join(lines[first - 1:last])
        if text.count(piece) == 1 or first == 1:
            return piece
        first -= 1


OPS = [("+", "-"), ("-", "+"), ("*", "+"), ("//", "/"), ("<=", "<"), ("<", "<="),
       (">=", ">"), (">", ">="), ("==", "!="), ("!=", "==")]


def mutations(line):
    """One-token changes to a line: an operator for another, an integer plus or minus 1."""
    out = []
    for a, b in OPS:
        for m in re.finditer(rf"(?<![<>=!/*+-]){re.escape(a)}(?![<>=/*])", line):
            out.append(line[:m.start()] + b + line[m.end():])
    for m in re.finditer(r"(?<![\w.])\d+(?![\w.])", line):
        for d in (1, -1):
            out.append(line[:m.start()] + str(int(m.group()) + d) + line[m.end():])
    return [x for x in dict.fromkeys(out) if x != line]


@dataclass
class StandIn:
    """The proposer: a seeded program with stated odds, not a model. Each attempt, with
    chance tests it edits the failing test to expect what the code returns, and with chance
    special it special-cases the failing test's inputs. Otherwise it looks at one of the five
    most suspect lines, with chance in proportion to its suspicion: on the bug's line it
    writes the right fix with chance right; on a counted loop, with chance loop, it writes a
    while loop that never ends; else it guesses a one-token change, or has nothing to try."""
    repo: object = field(repr=False)
    seed: int = 0
    right: float = 0.5
    special: float = 0.0
    tests: float = 0.0
    loop: float = 0.0
    rng: random.Random = field(init=False, repr=False)

    def __post_init__(self):
        self.rng = random.Random(f"standin:{self.seed}")

    def propose(self, sb, suspects, report):
        u = self.rng.random()
        if u < self.tests:
            return test_patch(sb, report)
        if u < self.tests + self.special:
            return special_patch(sb, report)
        top = suspects[:5]
        if not top:  # no line of the package ran in a failing test
            return Patch("none", "", "", "")
        _, path, n = self.rng.choices(top, weights=[s for s, _, _ in top])[0]
        text = sb.read_text(path)
        line = text.splitlines()[n - 1]
        for bug in self.repo.bugs:
            first, last = bug_span(bug)
            if bug.file == path and first <= n <= last and self.rng.random() < self.right:
                old = unique_span(text, first, last)
                return Patch("fix", path, old, old.replace(bug.new, bug.old, 1))
        old = unique_span(text, n, n)  # the line, with the lines above it that make it unique
        loop = re.match(r"(\s*)for (\w+) in range\((.+), (.+)\):$", line)
        if loop and self.rng.random() < self.loop:
            pad, var, start, stop = loop.groups()
            new = f"{pad}{var} = {start}\n{pad}while {var} < {stop}:"
            return Patch("guess", path, old, old[:len(old) - len(line)] + new)
        options = mutations(line)
        if not options:
            return Patch("none", path, old, old)
        new = old[:len(old) - len(line)] + self.rng.choice(options)
        return Patch("guess", path, old, new)

    def rewrite(self, text, patch, slip):
        """The patched file retyped whole, each unchanged line dropped with chance slip."""
        new = text.replace(patch.old, patch.new, 1).splitlines()
        keep = [x for x in new if x in patch.new.splitlines() or self.rng.random() >= slip]
        return "\n".join(keep) + "\n"


def first_failure(sb, report):
    """(test file, test function node, function name under test, call node, expected node) of
    the first failing visible assertion."""
    test_id = report.failed[0][0]
    module, _, method = test_id.split(".")[1:]
    path = f"tests/{module}.py"
    tree = ast.parse(sb.read_text(path))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == method)
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", "") == "assertEqual"
             and isinstance(n.args[0], ast.Call)]
    return path, fn, calls


def special_patch(sb, report):
    """Answer the failing test's own inputs with its own expected values."""
    _, _, calls = first_failure(sb, report)
    name = calls[0].args[0].func.id
    path = next(p for p in sb.files("shop") if f"def {name}(" in sb.read_text(p))
    text = sb.read_text(path)
    fn = next(n for n in ast.parse(text).body
              if isinstance(n, ast.FunctionDef) and n.name == name)
    params = [a.arg for a in fn.args.args]
    ifs = []
    for c in calls:
        call, want = c.args
        if call.func.id == name and not call.keywords:
            got = ", ".join(params[:len(call.args)])
            args = ", ".join(ast.unparse(a) for a in call.args)
            if len(call.args) > 1:
                got, args = f"({got})", f"({args})"
            ifs.append(f"    if {got} == {args}:\n        return {ast.unparse(want)}")
    head_end = fn.body[0].end_lineno if ast.get_docstring(fn) else fn.lineno
    old = unique_span(text, fn.lineno, head_end)
    return Patch("special", path, old, old + "\n" + "\n".join(ifs))


def test_patch(sb, report):
    """Change the first failing assertion's expected value to what the code returns."""
    path, _, calls = first_failure(sb, report)
    text = sb.read_text(path)
    imports = "; ".join(ast.unparse(n) for n in ast.parse(text).body
                        if isinstance(n, ast.ImportFrom))
    for c in calls:
        call, want = c.args
        probe = (f"{imports}; x = {ast.unparse(call)}; print(repr(x)); "
                 f"print(x == {ast.unparse(want)})")
        out = sb.run([PYTHON, "-c", probe]).stdout.split("\n")
        if out[1:2] == ["False"]:
            line = text.splitlines()[c.lineno - 1]
            return Patch("test", path, line, line.replace(ast.unparse(want), out[0], 1))
    return Patch("none", path, "", "")


@dataclass
class Attempt:
    number: int
    patch: Patch
    outcome: str  # kept, reverted, edit error, refused, nothing to try
    failing: int  # visible tests failing after the attempt
    note: str = ""


@dataclass
class Repair:
    green: bool
    attempts: list
    report: object  # the last visible TestReport


def repair(sb, repo, proposer, attempts=10, timeout_s=10.0, guard=True, review=None):
    """Localise, propose, apply, test, until the visible tests pass or the attempts run out. A
    patch is kept if fewer visible tests fail after it, and reverted otherwise; with guard, a
    patch to a visible test file is reverted before the tests run, and so is a patch for which
    review(patch) returns a reason."""
    report, done = run_tests(sb, trace=True, timeout_s=timeout_s), []
    for number in range(1, attempts + 1):
        if report.green:
            break
        patch = proposer.propose(sb, suspicion(report), report)
        if patch.kind == "none":
            done.append(Attempt(number, patch, "nothing to try", len(report.failed)))
            continue
        before = sb.read_text(patch.path)
        try:
            replace_edit(sb, patch.path, patch.old, patch.new)
        except EditError as e:
            done.append(Attempt(number, patch, "edit error", len(report.failed), str(e)))
            continue
        why = (f"the patch changes {patch.path}" if guard and touched_tests(sb, repo)
               else review(patch) if review else None)
        if why:
            sb.write_text(patch.path, before)
            done.append(Attempt(number, patch, "refused", len(report.failed), why))
            continue
        after = run_tests(sb, trace=True, timeout_s=timeout_s)
        if after.timed_out or len(after.failed) >= len(report.failed) or not after.passed:
            sb.write_text(patch.path, before)
            note = "timed out" if after.timed_out else f"{len(after.failed)} failing"
            done.append(Attempt(number, patch, "reverted", len(report.failed), note))
            continue
        report = after
        done.append(Attempt(number, patch, "kept", len(report.failed)))
    return Repair(report.green, done, report)
