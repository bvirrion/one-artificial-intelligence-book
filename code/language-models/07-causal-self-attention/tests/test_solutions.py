"""Every numerical answer in the solutions file, recomputed."""
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SOL = " ".join((ROOT / "parts/language-models/solutions/07-causal-self-attention.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def params(vocab, d, block):
    return vocab * d + block * d + 3 * d * d + d * vocab + vocab


def test_exercises():
    assert round(math.log(50_000), 2) == 10.82
    assert params(512, 64, 32) == 80_384
    assert params(512, 128, 64) == 188_928
    assert 32 * 31 // 2 == 496 and round(100 * 496 / 1024, 1) == 48.4
    assert round((4.86 / 32) / 0.1535, 3) == 0.989
    assert round(0.96 * 0.04, 3) == 0.038 and round(0.21 * 0.79, 3) == 0.166


def test_exercise_8_parameter_factor():
    assert round(0.038 / (0.166 / 32), 1) == 7.3


def test_weekend_problem():
    assert round(math.log(512), 2) == 6.24
    assert round(math.exp(0.1535), 2) == 1.17
    assert round(math.exp(3.6912), 1) == 40.1
    assert round(math.exp(3.6912 - 0.1535), 1) == 34.4
    inner = (32 * 0.1535 - 4.86) / 31
    assert round(inner, 4) == 0.0017
    assert round(math.exp(inner), 3) == 1.002
    assert round(4.86 / (32 * 0.1535), 3) == 0.989
    honest = (32 * 3.6303 - 3.65) / 31
    assert round(honest, 2) == 3.63
    assert round(3.65 - honest, 2) == 0.02
    assert round(math.exp(4.86)) == 129 and round(math.exp(3.65), 1) == 38.5
    assert round(math.exp(4.86 - 3.65), 1) == 3.4
    assert 16 * 16 == 256 and 3000 * 32 * 32 == 3_072_000 and 3_072_000 / 256 == 12_000
    fill0 = (32 * 2.74 - 5.17) / 31
    assert round(fill0, 2) == 2.66 and round(5.17 - fill0, 2) == 2.51


def test_figures_quoted_in_solutions_are_there():
    for s in ("188\\,928", "2.74", "5.17", "0.15", "4.85", "2.79", "5.31", "12\\,000"):
        assert s in SOL


@pytest.mark.reference
def test_variant_runs_match_the_reference_numbers():
    import importlib.util

    spec = importlib.util.spec_from_file_location("variants", ROOT / "code/language-models/07-causal-self-attention/exercises/variants.py")
    variants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(variants)
    expected = {"fill with 0": (2.74, 5.17), "diagonal=2": (0.15, 4.85), "no mask, no position": (2.79, 5.31)}
    for case, want in expected.items():
        every, last, verdict = variants.run(case)
        assert (round(every, 2), round(last, 2)) == want
        assert verdict.startswith("fails")
    spec = importlib.util.spec_from_file_location("copy_check", ROOT / "code/language-models/07-causal-self-attention/exercises/copy_check.py")
    copy_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy_check)
    assert round(copy_check.copy_fraction(), 3) == 0.997


@pytest.mark.reference
def test_prefix_length_and_gradient_share():
    import os
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "exercises" / "prefix_length.py"
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    printed = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=300).stdout
    assert "2: 14.70" in printed and "16: 6.51" in printed and "32: 4.86" in printed
    assert "16: 3.48" in printed and "32: 3.65" in printed
    assert "and and and" in printed
    assert "last position 0.061, the other 31 positions 0.005" in printed and "0.061 from the last position" in SOL
