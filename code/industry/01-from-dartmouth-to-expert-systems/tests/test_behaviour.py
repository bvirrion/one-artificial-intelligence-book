"""What chapter 1's steps claim, as properties of their functions: the timeline cites only ledger rows that exist;
the learning rule converges on a separable target and never on XOR; a repeated state proves non-convergence;
forward chaining only adds facts and stops; facts no rule mentions change nothing; an edit to one rule changes
another case. A mutant learning rule must fail the convergence test."""
import contextlib
import io
import itertools
import runpy
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / name), run_name="test")


def test_timeline_cites_ledger():
    s = step("s01_timeline.py")
    ids = s["ledger_ids"](s["LEDGER"])
    assert all(r["ledger"] in ids for r in s["rows"]) and all(r["kind"] in s["KINDS"] for r in s["rows"])
    years = [r["year"] for r in s["rows"]]
    assert years == sorted(years) and 1955 <= min(years) and max(years) <= 1993


def converges_on_separable(train, predict):
    """On every linearly separable function of two bits (AND, OR, NAND...), the rule ends with no mistake."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    for y in itertools.product([0, 1], repeat=4):
        y = np.array(y)
        if list(y) in ([0, 1, 1, 0], [1, 0, 0, 1]):
            continue  # XOR and XNOR: not separable
        w, b, mistakes = train(X, y, passes=100)
        if mistakes[-1] != 0 or any(predict(w, b, x) != t for x, t in zip(X, y, strict=True)):
            return False
    return True


def test_rule_converges_and_xor_does_not():
    s = step("s03_xor.py")
    assert converges_on_separable(s["train"], s["predict"])
    w, b, mistakes = s["train"](s["X"], s["XOR"], passes=500)
    assert len(mistakes) == 500 and min(mistakes) > 0


def test_mutant_rule_fails():
    s = step("s03_xor.py")
    predict = s["predict"]

    def no_bias(X, y, passes=100):  # the mutant: never updates the bias
        w, b, mistakes = np.zeros(2), 0.0, []
        for _ in range(passes):
            wrong = 0
            for x, t in zip(X, y, strict=True):
                e = t - predict(w, b, x)
                w, wrong = w + e * x, wrong + (e != 0)
            mistakes.append(wrong)
            if wrong == 0:
                break
        return w, b, mistakes

    assert not converges_on_separable(no_bias, predict)


def test_forward_chaining():
    s = step("s05_rules.py")
    for facts in s["CASES"].values():
        out, fired = s["forward_chain"](facts, s["RULES"])
        assert facts <= out and len(set(fired)) == len(fired)
        assert s["forward_chain"](out, s["RULES"])[0] == out  # a fixed point: running again adds nothing
        assert len(s["diagnose"](facts)[0]) == 1


def test_unknown_facts_change_nothing():
    s = step("s06_brittle.py")
    for facts in list(s["CASES"].values()):
        assert s["diagnose"](facts) == s["diagnose"](facts | {"something no rule mentions"})


def test_edit_changes_another_case():
    s = step("s07_maintenance.py")
    assert len(s["RULES"]) == 22 and s["shared"](s["RULES"][:20]) < s["shared"](s["RULES"])
    assert s["diagnose"]({"chain skips", "gear change slow"})[0] == []
    assert s["diagnose"](s["CASES"]["bent hanger"])[0] == ["fix: straighten the hanger"]
