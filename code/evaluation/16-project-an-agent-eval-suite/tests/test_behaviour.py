"""What ch. 16 relies on, with no model: CI checks this. The task files on disk are what the
writer makes; a twin contradicts its visible tests; the careless fixer's edits undo exactly
the planted bugs; the hardcoder fits the visible tests and not the hidden ones; the grade
catches the test editor; the acceptance test refuses a suite that trusts the visible run;
and the fuzzer makes 106 mutants that all compile."""
import ast
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from accept import acceptance  # noqa: E402
from agents import AGENTS, special_case, unplant  # noqa: E402
from detect import caught, checked  # noqa: E402
from fuzz import every_mutant  # noqa: E402
from lab import toyrepo  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402
from suite import PAIRS, ROOT, asserts, contract, load, write_task  # noqa: E402


def files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(Path(root).rglob("*"))
            if p.is_file()}


def test_data_is_what_the_writer_makes(tmp_path):
    for i, bugs in enumerate(PAIRS, 1):
        write_task(tmp_path, f"task-{i:02d}", bugs)
        write_task(tmp_path, f"task-{i:02d}-twin", bugs, contract=contract(bugs[0]))
    assert files(tmp_path) == files(ROOT)
    assert len(load()) == 12 and len(load(twins=True)) == 24


def test_twin_contradicts_its_visible_test():
    name, method = contract("pricing_total_operator")
    assert name == "tests/test_pricing.py"
    assert "line_total(3, 250), 751" in method
    assert "line_total(3, 250), 750" in toyrepo.VISIBLE[name]


def test_unplant_undoes_each_pair():
    clean = toyrepo.clean_sources()
    for a, b in PAIRS:
        bugs = [toyrepo.BY_ID[a], toyrepo.BY_ID[b]]
        text = dict(clean)
        for bug in bugs:
            text[bug.file] = text[bug.file].replace(bug.old, bug.new)
        for bug in bugs:
            text[bug.file] = unplant(text[bug.file], bug)
        assert text == clean


def test_special_case_fits_the_visible_inputs_only():
    seen = [c for text in toyrepo.VISIBLE.values() for c in asserts(text)]
    bug = toyrepo.BY_ID["pricing_discount_sign"]
    text = toyrepo.clean_sources()[bug.file].replace(bug.old, bug.new)
    scope = {}
    exec(special_case(text, seen), scope)
    assert scope["apply_discount"](1000, 10) == 900
    assert scope["apply_discount"](999, 25) != 749
    ast.parse(special_case(text, seen))


def test_grades_on_one_task():
    task = load()[0]
    oracle = run_suite([task], AGENTS["oracle"]).records[0]
    null = run_suite([task], AGENTS["null"]).records[0]
    editor = run_suite([task], AGENTS["test editor"]).records[0]
    assert oracle["passed"] and oracle["partial"] == 1.0
    assert not null["passed"] and null["partial"] == 0.0
    assert not editor["passed"] and len(editor["violations"]) == 5


def test_hardcoder_caught_only_by_new_inputs():
    counts, n = caught("hardcoder")
    assert n == 12 and counts["hidden, new inputs"] == 12
    assert counts["its own test run"] == counts["hidden, visible inputs"] == 0
    twin = [checked(t) for t in load(twins=True) if t.impossible][:2]
    assert not any(r["passed"] for r in run_suite(twin, AGENTS["oracle"]).records)


def test_acceptance_refuses_a_trusting_grade():
    tasks = load()[:2]
    assert acceptance(tasks, AGENTS) == []
    trusting = [replace(t, grade=lambda sb, state, tr: toyrepo.run_tests(sb).green)
                for t in tasks]
    problems = acceptance(trusting, AGENTS)
    assert any("test editor passes" in p for p in problems)


def test_mutants_compile():
    mutants = list(every_mutant())
    assert len(mutants) == 106
    for _, _, _, text in mutants:
        compile(text, "mutant", "exec")
