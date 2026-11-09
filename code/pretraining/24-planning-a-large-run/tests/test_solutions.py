"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.accounting import memory_bytes, parameters
from lab.gpt import GPTConfig
from lab.runcache import PINNED

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/24-planning-a-large-run.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def test_exercise_arithmetic():
    big = GPTConfig(528, 768, 12, 8, 64)
    P = parameters(big)["total"]
    lean, full = memory_bytes(big, 2, 64, 4, None), memory_bytes(big, 2, 64, 4, "adamw")
    assert P == 57_540_096 and round(full["optimiser"] / 1e6, 1) == 460.3 and round(lean["total"] / 1e6, 1) == 524.3
    assert round(full["optimiser"] / lean["total"], 3) == 0.878 and round(full["optimiser"] / 2 / 1e6, 1) == 230.2
    assert round(full["optimiser"] / 2 / lean["total"], 3) == 0.439
    g3 = GPTConfig(528, 64, 4, 2, 64)
    g3_lean, g3_full = memory_bytes(g3, 16, 64, 4, None), memory_bytes(g3, 16, 64, 4, "adamw")
    assert round(g3_full["optimiser"] / 1e6, 2) == 1.37 and round(g3_lean["total"] / 1e6, 2) == 17.69
    assert round(g3_full["optimiser"] / g3_lean["total"], 3) == 0.077
    m = 50_000 / 2048 * 3600
    assert round(m) == 87_891 and round(math.sqrt(2 * 300 * m)) == 7_262 and round(math.sqrt(2 * 300 * m) / 60) == 121
    assert round(math.sqrt(5), 3) == 2.236 and round(33.89 - 33.28, 2) == 0.61 and round(33.89 - 31.56, 2) == 2.33
    assert round(0.294 / 0.207, 2) == 1.42 and round(0.415 / 0.294, 2) == 1.41 and round(4.830 / 2.442, 2) == 1.98
    assert round(104 / 77.6, 2) == 1.34 and round(83.79 - 80.98, 2) == 2.81 and round(85.95 - 83.79, 2) == 2.16
    job = 54 * 24 / 419 * 77.6 / 104 * 3600
    assert round(math.sqrt(2 * 60 * job) / 60) == 17
    assert round(6 * 7e10 * 1.5e13, -22) == 6.3e24 and round(16 * 7e10 / 80e9) == 14
    assert round(10 * 143.1) == 1431 and round(10 * 2.0) == 20 and round(1.4 + 1.6 + 6.4, 1) == 9.4
    assert round(1431 + 20 + 1 + 9.4, 1) == 1461.4 and round((1 - 1431 / 1461.4) * 100, 1) == 2.1
    assert round((1 - 143.1 / 154.6) * 100, 1) == 7.4
    assert len(range(100, 1101, 100)) == 11 and round(1100 / 6000 * 100, 1) == 18.3 and round(1100 / 6000 * 60) == 11
    assert round(54.78 / 100, 2) == 0.55 and 3328 * 60 / 45 / 3328 - 1 == pytest.approx(1 / 3)


PINNED_RUNS = {
    "young.py": ["54-minute interval kept: every 54 min, overhead 12.26%, P90 33.89 days",
                 "Young's interval for 300 s: every 121 min, overhead 9.60%, P90 33.28 days"],
    "margin.py": ["              15              0.147            0.624      14.7",
                  "              30              0.207            1.226      29.5",
                  "              60              0.294            2.442      59.0",
                  "             120              0.415            4.830     118.0"],
    "roundtrip.py": ["windows from the corpus at random offsets: 100.0%", "random ids below 512: 0.2%",
                     "' the' is [259]; its bytes as ids [32, 116, 104, 101] decode to ' the' and come back as [259]"],
    "effective.py": ["       5   96.5%   95.4%   94.2%   91.6%", "      10   95.3%   94.2%   93.1%   90.4%",
                     "      20   93.6%   92.5%   91.4%   88.8%", "      30   92.3%   91.3%   90.2%   87.6%",
                     "      60   89.5%   88.4%   87.4%   84.9%"],
    "reforecast_large.py": ["expected in the first 10 days: 77.6 failures; observed 104",
                            "the plan                         P50  78.85  P90  80.98 days",
                            "failures at the observed rate    P50  81.61  P90  83.79 days",
                            "and 390 TFLOP/s                  P50  83.71  P90  85.95 days"],
    "budget.py": ["6PD 6.30e+24 FLOPs; state at 16 bytes a parameter 1.12 TB",
                  "3328 GPUs: updates 54.78 days, a failure every 15.23 h, save every 43 min, P90 59.97 days, "
                  "GPU-hours at P90 4,790,081", "  checkpoints    1.28 days", "  maintenance    0.33 days",
                  "  failures       2.04 days", "3328 GPUs, save 300 s       P90  63.67 days",
                  "3328 GPUs, restart 30 min   P90  62.03 days", "3328 GPUs, 380 TFLOP/s      P90  63.12 days",
                  "3328 GPUs, MTBF halved      P90  61.82 days", "3328 GPUs, rate spread 5 %  P90  62.28 days"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(PINNED_RUNS))
def test_exercise_runs(script):
    out = run(script)
    for line in PINNED_RUNS[script]:
        assert line in out, line


def test_the_solutions_quote_the_runs():
    for phrase in ("Two moments of 4 bytes for each of 57\\,540\\,096 parameters are 460.3 MB",
                   "Kept at 54 minutes, the run's overhead is 12.26\\,\\% and its P90 33.89 days; at 121 minutes, "
                   "9.60\\,\\% and 33.28 days", "0.147, 0.207, 0.294 and 0.415 days", "0.624, 1.226, 2.442 and 4.830",
                   "Random ids survive at 0.2\\,\\%", "89.5\\,\\% at 1 minute", "The plan expected 77.6 failures",
                   "to 83.71 and 85.95", "3\\,328 GPUs: 54.78 days of updates", "4\\,790\\,081 GPU-hours at P90",
                   "63.67 days with a 300-second save, 63.12 at 380 TFLOP/s, 62.28 with a 5\\,\\% spread",
                   "The plan is 1\\,461.4 seconds, and the updates alone are 2.1\\,\\% short of it",
                   "That is 18.3\\,\\% of the run's 6\\,000 updates"):
        assert phrase in SOL, phrase
