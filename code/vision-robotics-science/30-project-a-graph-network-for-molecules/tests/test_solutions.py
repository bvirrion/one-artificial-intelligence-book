"""The numbers the solutions quote: the hand computations (fast), and the exercise scripts'
results (marked `reference`; they need the local QM9 table and the cached runs, and skip
when the table is absent)."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
TABLE = ROOT / ".data-cache/qm9/qm9_derived.csv"
TEXT = (ROOT / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(
    encoding="utf8")
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", " ".join(TEXT.split()))


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True,
                         cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("bootstrap.py", ("by molecule: +0.061, interval +0.045 to +0.078",
                      "by scaffold group (1937 groups): interval +0.045 to +0.077")),
    ("ensemble.py", ("random : one network 0.219, five averaged 0.213, five with the trees 0.211",
                     "scaffold: one network 0.335, five averaged 0.325, five with the trees "
                     "0.339")),
    ("longer.py", ("graph : 6,000 steps 0.334 eV, 18,000 steps 0.311 eV; best validation at "
                   "step 18,000", "graph with distances: 6,000 steps 0.333 eV, 18,000 steps "
                   "0.311 eV; best validation at step 10,500")),
    ("counts_only.py", ("12 counts only : validation 0.433 eV, test 0.463 eV",
                        "environments only : validation 0.325 eV, test 0.373 eV",
                        "both (the baseline): validation 0.319 eV, test 0.395 eV")),
]


def test_hand_computations():
    seeds_r, seeds_s = (0.221, 0.213, 0.218, 0.221, 0.222), (0.334, 0.329, 0.336, 0.341, 0.335)
    assert round(sum(seeds_r) / 5, 3) == 0.219 and round(sum(seeds_s) / 5, 3) == 0.335
    assert abs(1 - 0.219 / 0.240 - 0.0875) < 1e-9 and round(1 - 0.335 / 0.395, 3) == 0.152
    assert round(0.395 / 0.240, 2) == 1.65 and round(0.335 / 0.219, 2) == 1.53
    trees, net = (0.10, 0.50, 0.30, 0.05, 0.80), (0.12, 0.35, 0.20, 0.07, 0.60)
    diffs = [round(a - b, 2) for a, b in zip(trees, net, strict=True)]
    assert diffs == [-0.02, 0.15, 0.10, -0.02, 0.20] and round(sum(diffs) / 5, 3) == 0.082
    assert round(sum(trees) / 5, 3) == 0.350 and round(sum(net) / 5, 3) == 0.268
    geo_s = (0.3334, 0.3281, 0.3274, 0.3134, 0.331)
    assert [round(100 * (1 - g / 0.3948)) for g in (max(geo_s), min(geo_s))] == [16, 21]
    assert round(100 * (1 - sum(geo_s) / 5 / 0.3948)) == 17
    geo_r = (0.2389, 0.2268, 0.2344, 0.2371, 0.2377)
    assert [round(100 * (1 - g / 0.2396)) for g in (max(geo_r), min(geo_r))] == [0, 5]
    assert round(100 * (1 - 0.311 / 0.395)) == 21 and round(100 * (1 - 0.335 / 0.373)) == 10
    for text in ("$1 - 0.219/0.240 = 8.75\\,\\%$", "$1 - 0.335/0.395 = 15.2\\,\\%$",
                 "their mean is $0.41/5 = 0.082$", "$1.75/5 = 0.350$ and $1.34/5 = 0.268$",
                 "17\\,\\% (16 to 21\\,\\%) with distances", "9\\,\\% (7 to 11) and 2\\,\\% (0 to 5)",
                 "$1 - 0.311/0.395 = 21\\,\\%$", "$1 - 0.335/0.373 = 10\\,\\%$"):
        assert text in SOL, text


@pytest.mark.reference
@pytest.mark.skipif(not TABLE.exists(), reason="the local QM9 table is absent")
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.skipif(not TABLE.exists(), reason="the local QM9 table is absent")
def test_cost_is_measured_and_quoted():
    out = run("cost.py")
    found = re.search(r"trees: ([0-9.]+) ms a molecule; graph: ([0-9.]+) ms", out)
    assert found and 0 < float(found[1]) < 50 and 0 < float(found[2]) < 50
    assert "ms a molecule" in SOL or "milliseconds" in SOL
