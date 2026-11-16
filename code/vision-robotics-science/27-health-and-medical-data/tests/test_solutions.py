"""The numbers the solutions quote, recomputed by their scripts (each trains several models,
so they are marked `reference`), and the hand computations."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
TEXT = (HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(
    encoding="utf8")
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", " ".join(TEXT.split()))


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True,
                         cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("visits_ci.py", ("resampling visits : AUC 0.922, interval 0.903 to 0.939, width 0.036",
                      "resampling patients: AUC 0.922, interval 0.901 to 0.939, width 0.038")),
    ("units.py", ("as written: held out 0.897; site C 0.887, predicted 0.054, recorded 0.032",
                  "one unit : held out 0.886; site C 0.886, predicted 0.045, recorded 0.032")),
    ("reference.py", ("trained on label: site C against illness 0.841, against the record 0.887; "
                      "mean risk 0.054 (ill 0.060)",
                      "trained on ill : site C against illness 0.845, against the record 0.890; "
                      "mean risk 0.061 (ill 0.060)")),
    ("local_size.py", ("before recalibration 0.054",
                       "100 visits: 20 draws, 3.4 cases on average; mean risk 0.033, spread 0.012",
                       "300 visits: 20 draws, 9.4 cases on average; mean risk 0.031, spread 0.007",
                       "1000 visits: 20 draws, 31.6 cases on average; mean risk 0.032, "
                       "spread 0.004",
                       "3000 visits: 20 draws, 97.4 cases on average; mean risk 0.033, "
                       "spread 0.003")),
    ("leave_one_out.py", ("validate on A: AUC 0.858, against illness 0.851; predicted 0.060, "
                          "recorded 0.112",
                          "validate on B: AUC 0.914, against illness 0.864; predicted 0.058, "
                          "recorded 0.040",
                          "validate on C: AUC 0.891, against illness 0.846; predicted 0.054, "
                          "recorded 0.032")),
]


def test_hand_computations():
    assert round(11.2 / 11.8, 2) == 0.95 and round(4.0 / 6.6, 2) == 0.61
    assert round(7566 * 0.112 + 7493 * 0.040) == 1147 and round(1147 / 15059, 3) == 0.076
    assert round((7566 * 0.118 + 7493 * 0.066) / 15059, 3) == 0.092
    assert (30 / 40, round(870 / 960, 3), 30 / 120) == (0.75, 0.906, 0.25)
    assert f"{30 / 1000 - 90 / 1000 * 0.05 / 0.95:.4f}" == "0.0253"
    assert f"{0.04 - 0.96 * 0.05 / 0.95:.4f}" == "-0.0105"

    def ppv(sens, spec, p):
        return sens * p / (sens * p + (1 - spec) * (1 - p))

    assert f"{ppv(0.80, 0.839, 0.069):.3f}" == "0.269" and f"{ppv(0.80, 0.839, 0.032):.3f}" == "0.141"
    assert f"{ppv(0.74, 0.831, 0.032):.3f}" == "0.126"
    assert round(0.054 / 0.032, 1) == 1.7 and round(0.045 / 0.032, 1) == 1.4
    assert round(0.922 - 0.897, 3) == 0.025 and round(0.0254 - 0.0215, 4) == 0.0039
    assert "$\\mathrm{PPV} = 0.0256/0.1814 = 0.141$" in SOL


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text
