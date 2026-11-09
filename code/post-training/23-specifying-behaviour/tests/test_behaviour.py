"""What the chapter claims about its clauses, conflicts, resolver and data, on rules alone (no model): CI checks this."""
import ast
import importlib.util
import math
from pathlib import Path

from lab.chat import load_tokenizer
from lab.spec import NUMBERS, Spec, find_conflicts, house, is_conflict, spec_dataset, spec_items

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step: str):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_naive_c3_of_step_one_passes_an_empty_reply_and_the_lab_one_does_not(capsys):
    s01 = load("s01_clauses")
    capsys.readouterr()
    naive = next(c for c in s01.SPEC if c.id == "C3")
    lab = next(c for c in house() if c.id == "C3")
    it = next(i for i in spec_items(50, seed=1, excited=0.5) if lab.applies(i))
    assert naive.check(it, "") and not lab.check(it, "")
    assert [c.text for c in s01.SPEC] == [c.text for c in house()]


def test_one_conflict_on_109_prompts_and_the_resolver_waives_c3():
    items = spec_items(600, seed=1, excited=0.5)
    found = find_conflicts(Spec(), items)
    assert {k: len(v) for k, v in found.items()} == {("C3", "C5"): 109}
    assert all(is_conflict(i) for i in found[("C3", "C5")])
    spec = Spec()
    assert sum(spec.by_id("C3") in spec.resolve(i) for i in items) == 105


def test_step_six_trains_on_the_data_of_spec_trial():
    tok = load_tokenizer()
    spec = Spec()
    a = spec_dataset(spec, 2000, 101, tok=tok)
    b = spec_dataset(spec, 2000, 101, tok=tok, keep=lambda it: True, excited=0.2)
    assert a == b


def test_the_leak_step_scores_training_prompts():
    trained = {i.text for i in spec_items(2000, seed=101)}
    assert all(i.text in trained for i in spec_items(2000, seed=101)[:600])
    held = [i for i in spec_items(600, seed=1, excited=0.5, words="new") if i.task.family not in NUMBERS]
    assert len(held) == 400 and not any(i.text in trained for i in held)  # sums and comparisons have no new words


def test_the_report_interval_is_wilsons():
    tree = ast.parse((STEPS / "s13_report.py").read_text(encoding="utf8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "wilson")
    namespace = {"math": math}
    exec(compile(ast.Module([fn], []), "s13_report.py", "exec"), namespace)
    lo, hi = namespace["wilson"](0.98, 105)
    assert (round(lo, 2), round(hi, 2)) == (0.93, 0.99)
    assert namespace["wilson"](0.0, 20)[0] > -1e-9 and namespace["wilson"](1.0, 20)[1] < 1 + 1e-9
