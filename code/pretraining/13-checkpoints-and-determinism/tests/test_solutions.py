"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/13-checkpoints-and-determinism.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


def test_sizes_restarts_and_audit():
    assert [12 * n for n in (1, 7, 70)] == [12, 84, 840] and 14 * 70 == 980 and 840 / 2 == 420 and 980 / 2 == 490
    assert round(48_000 / 5_789, 1) == 8.3 and 48_000 // 9 == 5_333 and round(5_333 / 57_885, 3) == 0.092
    assert round(6_000 / 57_885, 3) == 0.104 and 30 * 24 / 4 == 180 and round(100 / 180, 1) == 0.6
    assert round(14_633 / 24_000, 2) == 0.61 and 38_633 - 24_000 == 14_633
    assert round(0.043 / (3.63656601 - 3.63644202)) == 347
    assert round(3.91107044 - 3.91104868, 7) == 2.18e-5 and round(4.35535004 - 4.35534971, 8) == 3.3e-7
    costs = [0.0799, 0.2414, 0.7399]
    assert round(costs[1] / costs[0], 1) == 3.0 and round(costs[2] / costs[1], 1) == 3.1
    assert round(math.log2(3), 1) == 1.6
    out = run("audit.py")
    for row in ("pieces, hours: [30, 25, 6, 79, 60, 40]", "cursor lost 197.5", "coverage deficit, cursor lost: 0.506",
                "expected distinct 337.4, deficit 0.157"):
        assert row in out, row


@pytest.mark.reference
def test_exercise_runs():
    out = run("buffer_lost.py")
    assert "buffer left out                       48,000 distinct       0 trained on twice   12 shards never read" in out
    out = run("seed_offset.py")
    assert "cursor lost, seed + 1,500             38,633 distinct   9,367 trained on twice   36 shards never read" in out
    out = run("kernel_drift.py")
    for row in ("4.35534971 3.91107044 3.63656601", "4.35535004 3.91104868 3.63644202"):
        assert row in out, row
    out = run("interval.py")
    for row in ("kept, restarts every 500: held-out 3.6038", "every 500: held-out 3.6033", "every 200: held-out 3.6837",
                "every  50: held-out 4.3438"):
        assert row in out, row
