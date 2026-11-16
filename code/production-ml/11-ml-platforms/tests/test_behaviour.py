"""What ch. 11 relies on, checked in CI: the orchestrator orders steps after their inputs,
refuses a cycle and an input nobody writes; fingerprints follow content; a cached rerun
runs nothing, and a changed parameter reruns only what depends on it, stopping where the
output is unchanged; the template puts feature versions in the key and refuses a
configuration without an owner; the break-even and the default monitors add up."""
import ast
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
import pipekit as K  # noqa: E402
import platform_costs as P  # noqa: E402


def definitions(step):
    """A step's imports, constants, functions and classes, without its run."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign)
    tree.body = [n for n in tree.body if isinstance(n, keep)
                 and not (isinstance(n, ast.Assign) and not all(
                     isinstance(t, ast.Name) and t.id.isupper() for t in n.targets))]
    space = {}
    exec(compile(tree, step, "exec"), space)
    return space


def toy(scale=1, extra=0):
    return [K.Step("c", lambda b: b + extra, ("b",), ("c",)),
            K.Step("a", lambda n: np.arange(n), (), ("a",), {"n": 5}),
            K.Step("b", lambda a, scale: a * scale, ("a",), ("b",), {"scale": scale})]


def test_order_respects_inputs_and_refuses_cycles():
    assert [s.name for s in K.order(toy())] == ["a", "b", "c"]
    steps = toy()
    steps[1].inputs = ("c",)
    with pytest.raises(ValueError, match="cycle"):
        K.order(steps)
    steps = toy()
    steps[0].inputs = ("z",)
    with pytest.raises(ValueError, match="which no step writes"):
        K.order(steps)


def test_fingerprint_follows_content():
    assert K.fingerprint(np.arange(3)) == K.fingerprint(np.arange(3))
    assert K.fingerprint(np.arange(3)) != K.fingerprint(np.arange(3.0))
    assert K.fingerprint({"a": 1, "b": 2}) == K.fingerprint({"b": 2, "a": 1})


def test_cache_reruns_only_what_changed():
    with tempfile.TemporaryDirectory() as tmp:
        cache = K.Cache(tmp)
        _, ran = K.run(toy(), cache)
        assert ran == ["a", "b", "c"]
        assert K.run(toy(), cache)[1] == []
        assert K.run(toy(scale=2), cache)[1] == ["b", "c"]
        assert K.said(K.run(toy(scale=3), cache)[1], toy()) == "b, c"
        assert K.said([], toy()) == "nothing"


def test_template_versions_in_key_and_owner_required():
    S = definitions("s06_config")
    steps = S["pipeline"](S["CONFIGS"][0])
    features = next(s for s in steps if s.name == "features")
    assert features.params == {"views": {"card_orders_24h": 1, "device_orders_24h": 1}}
    with pytest.raises(ValueError, match="no owner"):
        S["pipeline"]({k: v for k, v in S["CONFIGS"][0].items() if k != "owner"})
    with pytest.raises(ValueError, match="is v1, not v2"):
        S["build"](None, None, {"card_orders_24h": 2})


def test_break_even_and_monitors_add_up():
    fixed = P.BUILD / P.MONTHS + P.TEAM
    saving = P.BEFORE - P.AFTER - P.ONBOARD / P.MONTHS
    assert P.break_even(P.BEFORE) == pytest.approx(fixed / saving)
    without, with_ = P.monthly(P.break_even(P.BEFORE), P.BEFORE)
    assert without == pytest.approx(with_)
    assert P.break_even(P.BEFORE, off_path=saving / (saving + P.EXCEPTION) + 1e-9) == float("inf")
    S = definitions("s08_monitoring_by_default")
    assert sum(len(S["monitors"](m[0])) for m in S["FLEET"]) == 183
