"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: each builds the generated shop and trains
its towers and ranker (30 to 50 s each)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/28-project-a-full-system-design.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'code'}{os.pathsep}{HERE / 'steps'}",
           "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 1
    assert round(1518 * 0.004, 2) == 6.07 and round(6.07 / 0.6, 1) == 10.1
    assert round(1518 * 0.00034, 2) == 0.52 and round(0.516 / 0.6, 2) == 0.86
    # exercise 2
    assert round((1 - 0.4) * (1 - 0.15) * (1 - 0.2 / 3), 3) == 0.476
    assert round(1 - 0.6 * 0.85 * (1 - 0.2 / 3), 3) == 0.524
    assert round(0.8 * 0.85 * (1 - 0.4 / 3), 3) == 0.589
    assert round(1 - 0.8 * 0.85 * (1 - 0.4 / 3), 3) == 0.411
    # exercise 4
    assert round(0.328 - 0.315, 3) == 0.013 and round(0.328 - 0.288, 2) == 0.04
    assert round(0.522 - 0.472, 2) == 0.05 and round(0.542 - 0.522, 2) == 0.02
    # exercise 7
    assert round(100 * 0.039 / 0.452, 1) == 8.6 and round(100 * 0.063 / 0.452, 1) == 13.9
    # exercise 8
    assert 37 / 200 == 0.185 and 3 / 200 == 0.015
    # the problem
    assert round(1 / 0.57, 2) == 1.75
    assert round(100 * 1.345 / 8.574, 1) == 15.7
    assert round(100 * 0.902 / 8.574, 1) == 10.5 and round(100 * 1.789 / 8.574, 1) == 20.9
    assert round(100 * 0.647 / 8.574, 1) == 7.5
    assert round(100 * (0.415 / 0.324 - 1)) == 28 and round(0.324 / 0.325, 2) == 1.00
    assert round(0.415 / 0.542, 2) == 0.77 and round(100 * (9.881 / 8.628 - 1), 1) == 14.5


SCRIPTS = {
    "exploration.py": ["0.00 0.328 0.472", "0.02 0.326 0.522", "0.10 0.315 0.542",
                       "0.30 0.288 0.543"],
    "fallback.py": ["has no vector: 447", "today's rule take rate 0.380",
                    "price factor 1.65 take rate 0.635"],
    "outcome_monitor.py": ["healthy 0.5417, with the fault 0.5250",
                           "take rate 17,965; share with no history 6.8",
                           "6.0 days against 3.3 minutes"],
    "revenue_test.py": ["8.587 -> 13.374: +55.7%, always-valid lower bound +46.0%",
                        "back per substitute taken: 0.111 -> 0.106 [-0.017, +0.006]",
                        "dearer per substitute taken: 0.452 -> 0.491 [+0.015, +0.063]"],
    "peeking.py": ["fixed-horizon 37, always-valid 3"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("$1\\,518 \\times 0.004 = 6.07$", "$6.07/0.6 = 10.1$, so 11 workers",
              "$1\\,518 \\times 0.00034 = 0.52$", "0.86 of the target", "1.21 busy",
              "0.4, $0.3/2 = 0.15$ and $0.2/3 = 0.0667$",
              "$(1 - 0.4)(1 - 0.15)(1 - 0.0667) = 0.476$", "take rate is 0.524",
              "$0.4/3 = 0.1333$", "$0.8 \\times 0.85 \\times 0.8667 = 0.589$",
              "a take rate of 0.411", "7.56 and 7.62 orders each",
              "0.328 and the ranker reaches 0.472", "0.326 and 0.522", "0.315 and 0.542",
              "0.288 and 0.543", "1.3 points at 10\\,\\%", "4 points at 30\\,\\%",
              "447 want an item", "0.380", "0.635", "0.5417 to 0.5250",
              "17\\,965 events", "6.0 days", "6.8 events, 3.3 minutes",
              "\\$8.587 to \\$13.374, $+55.7\\,\\%$", "$+46.0\\,\\%$",
              "0.111 to 0.106, $[-0.017, +0.006]$", "0.452 to 0.491, $[+0.015, +0.063]$",
              "8.6\\,\\%", "$0.063/0.452 = 13.9\\,\\%$", "37 of 200", "0.185",
              "calls 3, 0.015", "$1/0.57 = 1.75$", "$1.345/8.574 = +15.7\\,\\%$",
              "$[+10.5\\,\\%, +20.9\\,\\%]$", "$0.647/8.574 = +7.5\\,\\%$",
              "0.324 to 0.415, $+28\\,\\%$", "$0.324/0.325 = 1.00$",
              "$0.415/0.542 = 0.77$", "$9.881/8.628 = +14.5\\,\\%$", "\\$13.287 an order",
              "0.566, against 0.542", "2.19 times the mean"):
        assert s in SOL, s
