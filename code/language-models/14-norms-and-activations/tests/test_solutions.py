"""Every numerical answer in the solutions file, recomputed. Scripts that read the cached runs are `reference`."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.accounting import parameters
from lab.base_model import BASE, SMALL
from lab.modern import swiglu_hidden

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOLUTIONS = " ".join((ROOT / "parts/language-models/solutions/14-norms-and-activations.tex")
                     .read_text(encoding="utf8").split())
SOLUTIONS = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOLUTIONS)  # term links off


def script(name):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          env=env).stdout


def test_parameter_answers():
    assert 5 * SMALL.d == 320 and (2 * BASE.layers + 1) * BASE.d == 1_152
    assert swiglu_hidden(128) == 341 and 3 * 128 * 341 == 130_944 and 128 * 512 + 512 + 512 * 128 + 128 == 131_712
    assert 131_712 - 130_944 == 768 and round(768 / 131_712, 3) == 0.006
    assert 528 * 128 == 67_584 and round(67_584 / parameters(BASE)["total"], 3) == 0.072
    assert 50_257 * 768 == 38_597_376 and 124_439_808 + 38_597_376 == 163_037_184
    assert round(38_597_376 / 163_037_184, 3) == 0.237
    assert round(33_792 / 171_264, 3) == 0.197 and 203_392 - 170_752 == 32_640
    for number in ("1\\,152", "130\\,944", "131\\,712", "67\\,584", "7.2\\,\\%", "23.7\\,\\%", "32\\,640", "19.7\\,\\%"):
        assert number in SOLUTIONS, number


def test_noise_answers():
    sigma = 0.003
    assert round(sigma * math.sqrt(2 / 3), 4) == 0.0024 and round(2 * sigma * math.sqrt(2 / 3), 4) == 0.0049
    assert math.ceil((2 * sigma * math.sqrt(2) / 0.002) ** 2 - 1e-9) == 18
    assert round(1.693 * 0.0031, 4) == 0.0052
    assert round(0.0031 * math.sqrt(2), 4) == 0.0044 and round(0.0031 * math.sqrt(2 / 3), 4) == 0.0025
    for number in ("0.0049", "n \\ge 18", "0.0052", "0.0044", "0.0025"):
        assert number in SOLUTIONS, number


def test_flop_answers():
    gelu = 2 * 2 * 64 * 256 + (256 + 64) + 256
    swiglu = 3 * 2 * 64 * 171 + 171 + 171
    wide = 3 * 2 * 64 * 256 + 256 + 256
    assert (gelu, swiglu, wide) == (66_112, 66_006, 98_816) and round(wide / gelu - 1, 2) == 0.49
    assert abs(swiglu / gelu - 1) < 0.002


def test_norm_timing_prints_three_norms_three_times():
    out = script("norm_timing.py")
    times = {name: [] for name in ("LayerNorm", "RMSNorm", "nn.RMSNorm")}
    for name, micro in re.findall(r"(LayerNorm|nn\.RMSNorm|RMSNorm)\s*: median (\d+) microseconds", out):
        times[name].append(int(micro))
    assert all(len(v) == 3 for v in times.values())


@pytest.mark.reference
def test_norm_timing_rmsnorm_is_slower_here():
    out = script("norm_timing.py")
    med = {n: sorted(int(m) for k, m in re.findall(r"(\S+)\s*: median (\d+)", out) if k == n)[1]
           for n in ("LayerNorm", "RMSNorm", "nn.RMSNorm")}
    assert med["RMSNorm"] > 1.5 * med["LayerNorm"] and med["nn.RMSNorm"] > 1.5 * med["LayerNorm"]


@pytest.mark.reference
def test_paired_answers():
    out = script("paired.py")
    for line in ("rmsnorm      +0.0017  +0.0029  -0.0013  +0.0037        0.0024      0.0015",
                 "swiglu       +0.1144  +0.1140  +0.1130  +0.1162        0.0028      0.0010",
                 "tied         -0.0121  -0.0126  -0.0113  -0.0125        0.0031      0.0004"):
        assert line in out, line
    assert "0.0030      0.0038" in out and "0.0035      0.0047" in out


@pytest.mark.reference
def test_pairs_answer():
    out = script("pairs.py")
    for line in ("rmsnorm + swiglu  +0.1127   +0.1161                       -0.0034",
                 "rmsnorm + tied    -0.0138   -0.0104                       -0.0034",
                 "swiglu + tied     +0.0307   +0.1023                       -0.0716",
                 "all three         +0.0330   +0.1040 (sum of three)          -0.0710"):
        assert line in out, line
    assert round(0.0307 + 0.0121, 3) == 0.043
