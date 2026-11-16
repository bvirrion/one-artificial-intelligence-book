"""Every numerical answer in the solutions file, recomputed or checked against the outputs; the
digits of exercise scripts carry the reference mark."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join(
    (ROOT / "parts/generative-media/solutions/20-vision-transformers.tex")
    .read_text(encoding="utf8")
    .split()
)
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
OUT = HERE / "outputs"
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run(
        [sys.executable, str(HERE / "exercises" / script)],
        capture_output=True,
        text=True,
        env=ENV,
        timeout=3600,
        cwd=HERE / "exercises",
    ).stdout


def test_by_hand():
    assert [(32 // p) ** 2 for p in (2, 4, 8)] == [256, 64, 16]
    assert [3 * p * p for p in (2, 4, 8)] == [12, 48, 192]
    block = 2 * 64 + 4 * (32 * 32 + 32) + (32 * 128 + 128 + 128 * 32 + 32)
    assert block == 12_704 and 48 * 32 + 32 + 32 + 65 * 32 + 2 * block + 64 + 33 * 25 == 29_977
    cost = [12 * n * 1024 + 2 * n * n * 32 for n in (17, 65, 257)]
    assert cost == [227_392, 1_069_120, 7_385_152] and 6 * 32 == 192
    assert (round(cost[1] / cost[0], 1), round(cost[2] / cost[1], 1)) == (4.7, 6.9)
    assert (round(36 / 10, 1), round(332 / 36, 1)) == (3.6, 9.2)
    assert (1024 // 16) ** 2 == 4096 and 4096 ** 2 == 16_777_216


@pytest.mark.reference
def test_exercises():
    shift = run("translate.py")
    assert "    0      100.0%       73.8%      100.0%       57.6%     2000" in shift
    assert "    6      100.0%       70.2%      100.0%       50.2%     1443" in shift
    pool = run("pool.py")
    assert "class token       100.0%     71.1%     98.9%     99.7%     92.4%" in pool
    assert "mean of patches   100.0%     55.7%     97.4%     94.2%     89.2%" in pool
    for n in ("73.8", "70.2", "57.6", "50.2", "71.1", "55.7", "92.4", "89.2", "15.4", "3.2"):
        assert n in SOL
