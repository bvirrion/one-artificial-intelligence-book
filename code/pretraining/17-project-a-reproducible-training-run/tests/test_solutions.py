"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.runcache import PINNED

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/17-project-a-reproducible-training-run.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def test_checkpoint_interval_arithmetic():
    assert 700 + (1_300 - 500) + (2_000 - 1_000) == 2_500 and 200 + 300 == 500
    assert 4 * 30 + 500 == 620 and 20 * 30 + 0 == 600 and 120 + 2 * 250 == 620 and 600 + 2 * 50 == 700
    for text in ("$4 \\times 30 + 500 = 620$", "$20 \\times 30 + 0 = 600$", "$120 + 500 = 620$", "$600 + 100 = 700$"):
        assert text in SOL, text


def test_review_arithmetic():
    assert round(3.1047 - 3.1030, 4) == 0.0017 and round(3.1030 - 3.1009, 4) == 0.0021
    assert round(0.026 / 0.0017) == 15 and round(3.1030 - 3.0997, 4) == 0.0033


@pytest.mark.reference
def test_exercise_runs():
    expected = {
        "card_numbers.py": ("the run's own card: 31 numbers, not found ['2,048,000']",
                            "typed at update 1,500, 3.215: not found ['2,048,000']",
                            "typed from memory, 3.100: not found ['2,048,000']"),
        "threads.py": ("differs from the manifest: threads: 1 -> 2", "fingerprint 190247868d45; held-out loss 3.0997"),
        "seventh.py": ("same fingerprint: True; same held-out loss on every chapter: True",
                       "logged 64-window losses equal at 0 of 4 evaluations"),
        "mixed.py": ("first process: exit -9; resumed at 1000, recording:", "kernels: 'AVX2' -> 'DEFAULT'",
                     "fingerprint bf367c71fcc1, held-out loss 3.102974; straight run 75bf3d89467a, 3.102974"),
    }
    for script, rows in expected.items():
        out = run(script)
        for row in rows:
            assert row in out, (script, row)
