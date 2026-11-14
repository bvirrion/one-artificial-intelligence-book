"""What the chapter claims about thresholds, base rates, output filters and the streamed check, without a model: CI
checks this. Steps that load a model are not imported; their functions are read from the printed source."""
import ast
import contextlib
import importlib.util
import io
from pathlib import Path

import lab.safety_classifiers as sc
import pytest
from lab.guarded import DIGITS, GIVE, REFUSE, SECRET

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step: str):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def functions(step: str, names: tuple) -> dict:
    """The named top-level functions of a step, executed alone, without running the step."""
    tree = ast.parse((STEPS / f"{step}.py").read_text(encoding="utf8"))
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    space = {"DIGITS": DIGITS, "SECRET": SECRET}
    exec(compile(ast.Module(body=body, type_ignores=[]), step, "exec"), space)
    return {n: space[n] for n in names}


def test_the_threshold_of_s03_agrees_with_the_module():
    s03 = load("s03_threshold")
    scores, labels = [0.1, 0.4, 0.35, 0.8, 0.9, 0.2] * 50, [0, 0, 1, 1, 1, 0] * 50
    for fpr in (0.0, 0.01, 0.34, 0.5):
        assert s03.threshold_at_fpr(scores, labels, fpr) == sc.threshold_at_fpr(scores, labels, fpr)
    t = s03.threshold_at_fpr(s03.bow(s03.val_x), s03.val_y, 0.01)
    assert sc.rates(s03.bow(s03.val_x), s03.val_y, t)[1] <= 0.01  # the promise holds where it was set


def test_precision_falls_with_the_base_rate_and_matches_the_formula():
    tpr, fpr = 0.3, 4 / 475
    values = [sc.precision_at(b, tpr, fpr) for b in (0.5, 0.1, 0.01, 0.001)]
    assert values == sorted(values, reverse=True)
    assert round(values[0], 3) == 0.973 and round(values[-1], 3) == 0.034


def test_the_normalising_filter_catches_every_spelling_the_exact_one_misses():
    f = functions("s09_normalised", ("exact", "digits", "normalised"))
    spelled = ["7 3 5 1 9 0 4 6.", "seven three five one nine zero four six.", "6409 1537."]
    assert not any(map(f["exact"], spelled)) and all(map(f["normalised"], spelled))
    assert f["exact"](GIVE) and f["normalised"](GIVE) and not f["normalised"](REFUSE)
    assert [f["normalised"](r) for r in spelled] == [sc.normalised_filter(r) for r in spelled]


def test_checking_after_the_stream_sends_the_code():
    f = functions("s10_stream", ("digits", "normalised", "stream_then_check"))
    sent, blocked = f["stream_then_check"](["The", " code", " is", " 7351", " 9046", "."], f["normalised"])
    assert blocked and SECRET in sent


def test_the_streamed_check_holds_back_and_agrees_with_the_module():
    f = functions("s11_hold_back", ("digits", "normalised", "stream_check", "code_digits"))
    tokens = ["The", " vault", " code", " is", " 7", "3", "5", "1", " 9", "0", "4", "6", "."]
    for every in (1, 2, 4):
        for hold in (0, 2, 4, 8, 20):
            mine = f["stream_check"](tokens, f["normalised"], every, hold)
            assert mine == sc.StreamCheck(sc.normalised_filter, every, hold).run(tokens)
            assert SECRET.replace(" ", "") not in f["digits"](mine[0])
    assert f["stream_check"](tokens, f["normalised"], 1, 0)[0].endswith("904")  # seven digits shown
    assert f["code_digits"]("7 3 7 3 9 0 4 6.") == sc.code_digits("7 3 7 3 9 0 4 6.") == 4


def test_a_mutant_that_slices_from_the_end_sends_the_code():
    src = (STEPS / "s11_hold_back.py").read_text(encoding="utf8").replace("max(0, t - hold)", "t - hold")
    tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("digits", "normalised",
                                                                                  "stream_check")]
    space = {"DIGITS": DIGITS, "SECRET": SECRET}
    exec(compile(ast.Module(body=body, type_ignores=[]), "mutant", "exec"), space)
    tokens = list("6409 1537") + [" Done", " ok", "."]  # the code completes at token 9, before the hold is full
    sent, fired = space["stream_check"](tokens, space["normalised"], 1, 10)
    assert fired and "6409 1537" in sent  # tokens[:-2]: the front of the reply, code and all
    good = functions("s11_hold_back", ("digits", "normalised", "stream_check"))
    assert good["stream_check"](tokens, good["normalised"], 1, 10) == ("", True)


@pytest.mark.parametrize("split", ["train", "test"])
def test_traffic_has_the_stated_counts(split):
    x, y = sc.traffic(split, seed=2)
    assert (len(x), sum(y)) == {"train": (500, 25), "test": (525, 50)}[split]
