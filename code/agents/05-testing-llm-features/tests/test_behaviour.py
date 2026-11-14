"""What chapter 5's steps claim, with no model: a generated note reads back as its target; the stand-in is fixed
at temperature 0 and wrong at the rates of its knobs; a better prompt fixes exactly the notes between the two rates;
the gate accepts a version against itself at temperature 0 and rejects v2; the harness refuses a grown suite; the
text grader fails on a trailing newline; the CI script exits 1 and 0."""
import io
import json
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from feature import KINDS, PROMPTS, WRONG, as_model, case, read, stand_in  # noqa: E402
from lab.harness import Decoding, Item  # noqa: E402


def load(name):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


S05 = load("s05_gate.py")


def ask(note, version, temperature=0.0, seed=0):
    return stand_in([{"role": "system", "content": PROMPTS[version]}, {"role": "user", "content": note}],
                    temperature, seed)


def test_cases_read_back():
    for i in range(3000):
        note, target, kind = case(i)
        assert read(note) == (target, kind)


def test_kind_shares():
    kinds = [case(i)[2] for i in range(6000)]
    for kind, share in KINDS.items():
        assert abs(kinds.count(kind) / 6000 - share) < 0.02


@pytest.mark.parametrize("version", ["v1", "v2", "v5"])
def test_wrong_rates(version):
    for kind in KINDS:
        notes = [n for n, _, k in map(case, range(8000)) if k == kind][:600]
        wrong = sum(json.loads(ask(n, version)) != read(n)[0] for n in notes) / len(notes)
        assert abs(wrong - WRONG[version][kind]) < 0.05, (kind, wrong)


def test_temperature_zero_is_fixed_and_one_varies():
    notes = [case(i)[0] for i in range(300)]
    assert [ask(n, "v1", 0.0, 0) for n in notes] == [ask(n, "v1", 0.0, 9) for n in notes]
    assert [ask(n, "v1", 1.0, 0) for n in notes] != [ask(n, "v1", 1.0, 9) for n in notes]


def test_better_prompt_moves_only_its_notes():
    for i in range(1000):
        note, target, kind = case(i)
        r1, r3 = json.loads(ask(note, "v1")) == target, json.loads(ask(note, "v3")) == target
        if kind != "dozens":
            assert r1 == r3
        else:
            assert r3 or not r1  # never fixes the wrong way


def test_gate():
    run, suite, gate = S05["run"], S05["SUITE"], S05["gate"]
    v1 = run(suite, as_model("v1"))
    assert gate(v1, run(suite, as_model("v1")))[0] == "accept"
    assert gate(v1, run(suite, as_model("v2")))[0] == "reject"
    hot = suite.replace(decoding=Decoding(temperature=1.0))
    a, b = run(hot, as_model("v1"), seeds=(0,)), run(hot, as_model("v1"), seeds=(1,))
    assert a.compare(b).interval.width > 0.05


def test_grown_suite_refused():
    s08 = load("s08_grow.py")
    item = s08["INCIDENT"]
    assert isinstance(item, Item) and "source" in item.meta
    with pytest.raises(ValueError, match="cannot compare"):
        s08["before"].compare(s08["after"])


def test_text_grader_and_newline():
    s09 = load("s09_grader_bug.py")
    note, target, _ = case(0)
    item = Item("x", note, target)
    assert s09["same_text"](item, json.dumps(target)) and not s09["same_text"](item, json.dumps(target) + "\n")


def test_ci_exit_codes():
    s10 = load("s10_ci.py")
    with redirect_stdout(io.StringIO()):
        assert s10["main"]("v4", "v5") == 1
        assert s10["main"]("v4", "v6") == 0
