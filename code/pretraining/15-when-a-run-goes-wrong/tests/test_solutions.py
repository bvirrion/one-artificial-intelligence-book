"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/15-when-a-run-goes-wrong.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


def test_skips_shard_and_checkpoint_arithmetic():
    p = 1 - 0.998**16
    assert round(p, 4) == 0.0315 and round(700 * p, 1) == 22.1 and round(math.sqrt(22.1), 1) == 4.7
    assert round(1 - 0.98**16, 3) == 0.276 and round(700 * (1 - 0.98**16)) == 193
    assert round(math.log(528), 3) == 6.269 and round(0.75 * 3.780 + 0.25 * 6.269, 3) == 4.402
    assert round(4.520 - 4.402, 3) == 0.118 and round(4 * 0.118, 2) == 0.47
    assert 124_900 - 120_000 == 4_900 and 4_900 * 1.2 == 5_880 and round(5_880 / 3600, 2) == 1.63
    assert round(3_900 * 1.2 / 3600, 2) == 1.30 and round(1_000 * 1.2 / 3600, 2) == 0.33
    assert 300 * 40 == 12_000 and round(12_000 / 3600, 2) == 3.33 and (2_000 - 500) / 2 * 1.2 == 900
    assert round(12_000 / 900) == 13
    for text in ("$700 \\times 0.0315 = 22.1$", "$0.75 \\times 3.780 + 0.25 \\times 6.269 = 4.402$",
                 "$4\\,900 \\times 1.2 = 5\\,880$", "$12\\,000/900 \\approx 13$"):
        assert text in SOL, text


def test_night_shift_arithmetic():
    hours = {k: round(v * 1.5 / 3600, 2) for k, v in
             {"1": 81_240 - 80_000, "2": 84_400 - 82_000, "3": 87_600 - 86_000, "4": 89_700 - 88_000,
              "5": 93_300 - 92_000, "6": 95_300 - 94_000}.items()}
    assert hours == {"1": 0.52, "2": 1.0, "3": 0.67, "4": 0.71, "5": 0.54, "6": 0.54}
    assert round(200_000 * 1.5 / 3600) == 83 and round(1.0 / (200_000 * 1.5 / 3600) * 100, 1) == 1.2
    assert round(41 / 0.6) == 68 and round(0.09 / 0.02, 1) == 4.5


def test_exercise_arithmetic():
    assert round(3.523 - 3.495, 3) == 0.028 and round(0.028 / 5, 3) == 0.006 and round(0.079 / 20, 3) == 0.004
    assert round(3.574 - 3.495, 3) == 0.079 and round(1.0 / 0.43, 1) == 2.3 and round(15 / 0.43) == 35
    assert round(4.562 - 4.191, 2) == 0.37 and round(3 / 4_500, 6) == 0.000667 and round(200_000 * 3 / 4_500) == 133
    assert 8e-3 * 4 == 3.2e-2


@pytest.mark.reference
def test_exercise_runs():
    out = run('poison_rate.py')
    for row in (
            'a poisoned batch every 1000 updates: held-out at 1000 3.496',
            'a poisoned batch every  200 updates: held-out at 1000 3.523',
            'a poisoned batch every   50 updates: held-out at 1000 3.574',
    ):
        assert row in out, row
    out = run('anomaly.py')
    for row in (
            "update 333: Function 'MulBackward0' returned nan values in its 0th output.",
    ):
        assert row in out, row
    out = run('hot_clip.py')
    for row in (
            '4x peak, clip 1.0: held-out 5.323 5.150 4.927 4.843 4.771 4.727 4.669 4.618 4.583 4.562',
            '4x peak, no clip: held-out 5.090 4.848 4.728 4.660 4.610 4.543 4.436 4.344 4.259 4.191',
    ):
        assert row in out, row
    out = run('watch_tune.py')
    for row in (
            'spike threshold   healthy runs with a loss-spike alarm   faults with one',
            '              3                       2 of 5                 5 of 8: poison, shard, typo, uncapped, frozen',
            '              4                       0 of 5                 4 of 8: poison, shard, typo, uncapped',
            '              6                       0 of 5                 4 of 8: poison, shard, typo, uncapped',
            '              8                       0 of 5                 3 of 8: poison, shard, typo',
    ):
        assert row in out, row
    out = run('stuck_queue.py')
    for row in (
            "no batch for 2 s after 6 batches: the loader's producer is gone",
    ):
        assert row in out, row
