"""What the chapter claims about schedules, the paired comparison and the survey, on small cases: CI checks this."""
import ast
import math
import subprocess
import sys
from pathlib import Path

import pytest
from lab.run import compare_runs
from lab.schedules import warmup_cosine

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))

    def named(target):
        return getattr(target, "id", "") in names or any(getattr(e, "id", "") in names for e in getattr(target, "elts", []))

    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(named(t) for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def test_the_survey_prints_six_runs_and_their_spread():
    out = subprocess.run([sys.executable, str(STEPS / "s01_survey.py")], capture_output=True, text=True,
                         check=True).stdout
    assert len(out.splitlines()) == 9 and "a factor of 5.0" in out and "beta2 = 0.95 in 5 of 6 rows" in out


def test_the_cosine_by_hand_turns_back_up_and_the_labs_does_not():
    ns = defs("s05_length.py", "cosine_by_hand", "floor_tenth")
    hand = [ns["cosine_by_hand"](s, 1000, 100, 2e-3) for s in range(2000)]
    lab = [warmup_cosine(s, 1000, 100, 2e-3) for s in range(2000)]
    assert hand[:1000] == pytest.approx(lab[:1000], abs=1e-12)  # the same rate up to the planned end
    assert lab[-1] == 0.0 and hand[-1] > 0.9 * 2e-3  # then the hand-written one finishes near the peak
    assert abs(ns["floor_tenth"](1999, 2000, 100, 2e-3) - 2e-4) < 1e-8


def test_the_steps_comparison_and_the_labs_agree():
    ns = defs("s09_protocol.py", "T95", "compare")
    def run_fn(arm, seed):
        return 3.0 + 0.01 * math.sin(seed) + arm + 0.002 * math.cos(3 * seed) * (arm != 0)

    mean, low, high, verdict = ns["compare"](run_fn, 0.0, -0.004, [1, 2, 3, 4, 5])
    lab = compare_runs(run_fn, 0.0, -0.004, [1, 2, 3, 4, 5])
    assert (mean, low, high) == pytest.approx((lab["diff"], lab["low"], lab["high"]), abs=1e-12)
    assert verdict == lab["verdict"]
    assert verdict == "b better"


def test_pairing_removes_the_shared_seed_effect():
    """A seed effect common to both arms cancels in a paired difference and doubles the variance of an unpaired one."""
    def run_fn(arm, seed):
        return 3.0 + 0.01 * math.sin(7 * seed) + arm

    paired = compare_runs(run_fn, 0.0, -0.002, [1, 2, 3, 4, 5])
    unpaired = [run_fn(-0.002, s + 5) - run_fn(0.0, s) for s in range(1, 6)]
    assert paired["se"] < 1e-12 and paired["verdict"] == "b better"
    assert max(unpaired) - min(unpaired) > 0.01
