"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/10-initialisation-and-weight-decay-for-language-models.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


def test_stream_and_first_loss_arithmetic():
    v0, v = 0.028**2, 0.00047
    assert round(math.sqrt(v0 + 96 * v), 3) == 0.214 and round(math.sqrt(v0 + 192 * v), 3) == 0.302
    assert round(math.sqrt(v0 + v), 3) == 0.035 and round(1 / math.sqrt(96), 3) == 0.102
    assert round(0.316 / 8, 3) == 0.040 and round(0.316 / 64, 4) == 0.0049 and round(0.02 * 64, 2) == 1.28
    assert round(math.sqrt(2 * 0.05), 3) == 0.316
    for phrase in ("a standard deviation of 0.214", "so 0.302", "$1/\\sqrt{96} = 0.102$", "0.040 at $d = 64$",
                   "0.0049 at $d = 4\\,096$"):
        assert phrase in SOL, phrase


def test_expected_maximum_of_528_normals():
    torch.manual_seed(0)
    assert round(torch.randn(20000, 528).max(1).values.mean().item(), 2) == 3.06
    assert round(7.864 * 3.06, 1) == 24.1 and round(23.593 * 3.06, 1) == 72.2


def test_rare_rows_shrink_by_the_decay_factor():
    assert round(0.161 * 0.8186, 3) == 0.132 and round(1 - 0.599 / 0.678, 2) == 0.12 and "by 12\\,\\%" in SOL


def test_the_depth_budget():
    d, nv, T, N = 1024, 50257, 2048, 48
    assert round(8e-4 + 96 * 0.05, 2) == 4.80 and round(math.sqrt(4.8008), 2) == 2.19
    assert round(math.sqrt(8e-4 + 0.05), 3) == 0.225
    assert round(math.log(nv), 3) == 10.825 and round(0.64**2 / 2, 3) == 0.205 and round(0.205 / 0.0128) == 16
    assert round(math.log(nv) + 0.5, 2) == 11.32
    block = 4 * d * d + (8 * d * d + 5 * d) + 4 * d
    total = nv * d + T * d + N * block + 2 * d + nv * d
    decay = N * 12 * d * d + nv * d
    assert block == 12592128 and total == 709447680 and decay == 655442944 and round(100 * decay / total, 1) == 92.4
    assert total - nv * d == 657984512 and round(100 * N * 12 * d * d / (total - nv * d), 1) == 91.8
    for phrase in ("$709\\,447\\,680$", "$655\\,442\\,944$ in all, 92.4\\,\\%", "91.8\\,\\%", "11.32", "0.225"):
        assert phrase in SOL, phrase


def test_shrink_and_head_scale_runs():
    out = run("shrink.py")
    assert "sum of the learning rates over the run: 2.0020" in out
    for row in ("   0.01    0.9802            0.9802", "   0.10    0.8186            0.8186",
                "   1.00    0.1349            0.1351"):
        assert row in out, row
    out = run("head_scale.py")
    for row in ("     0.02        0.157       6.281           6.281", "     0.10        0.786       6.576           6.578",
                "     1.00        7.864      24.271          37.193", "     3.00       23.593      71.684         284.580"):
        assert row in out, row


@pytest.mark.reference
def test_exercise_training_runs():
    out = run("zero_branch.py")
    assert "   1            5.023     4.396" in out and "   2            4.971     4.437" in out
    out = run("rare_rows.py")
    assert "rarest 50 tokens: 0 occurrences; commonest 50: 1,886,603" in out
    assert "the lab's, matrices            0.599        0.132     3.271" in out
    assert "by type                        0.678        0.161     3.272" in out
    out = run("depth16.py")
    assert "1     5.278   5.003   4.575 4.509" in out and "2     5.254   5.021   4.759 4.401" in out
