"""The numbers chapter 6's solutions quote. The bit-level exercises are exact anywhere; the ones
that train SMALL, and the weekend problem's census, are `reference` tests of this machine."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/06-number-formats-and-mixed-precision.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    return subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                          text=True, check=True).stdout


def test_exact():
    ex1 = run("ex1_decode")
    assert "by hand                65504.0, numpy 65504.0" in ex1
    assert "by hand  5.960464477539063e-08" in ex1 and "by hand                    nan" in ex1
    ex2 = run("ex2_spacing")
    assert "256: 0.25, 2048: 2" in ex2 and "256: 2, 2048: 16" in ex2 and "32768: 256" in ex2
    assert "n + 1 == n from n = 2048" in ex2 and "n + 1 == n from n = 256" in ex2
    ex4 = run("ex4_accumulate")
    assert "bfloat16 total 256; float32 total 10000; Kahan in bfloat16 9984" in ex4
    assert "torch.sum on bfloat16: 9984" in ex4 and "give 9\\,984" in SOL


@pytest.mark.reference
def test_census_and_window():
    ex3 = run("ex3_which_tensors")
    for phrase in ("blocks.1.attention.key.weight     99.0%", "query.weight   96.6%",
                   "head.weight                       52.4%", "153,216 nonzero entries: 19.1%",
                   "step 100: float32 4.375, float16 unscaled 4.379",
                   "step 300: float32 3.976, float16 unscaled 3.974", "skipped 0"):
        assert phrase in ex3, phrase
    pb = run("pb_scale_window")
    assert "k =  256: 99% nonzero for S = 2^8 to 2^28, 99% normal for S = 2^19 to 2^28" in pb
    assert "k =    1: 99% nonzero for S = 2^0 to 2^20" in pb and "2^23 to 2^32" in pb
    assert pb.count("loses 0.00%") == 3
    assert "scales from $2^{8}$ to $2^{28}$" in SOL


@pytest.mark.reference
def test_stochastic_and_overflow():
    ex5 = run("ex5_stochastic")
    assert "sum to 256 to 256" in ex5 and "sum to 9536 to 10624, mean 9984" in ex5
    assert "move 0.311" in ex5 and "move 1.012" in ex5 and "1.012 with stochastic" in SOL
    ex7 = run("ex7_find_overflow").splitlines()
    assert "blocks.1.feed_forward.1 (Gate), gradient at its input" in ex7[1]
    assert "blocks.1.feed_forward.0 (Linear)" in ex7[2]


@pytest.mark.reference
def test_training_exercises():
    ex6 = run("ex6_clip_training")
    assert "unscale then clip 3.898, clip then unscale 3.943" in ex6
    assert "unscale then clip 4.036, clip then unscale 6.280" in ex6
    ex8 = run("ex8_fp8_training")
    assert "4.375, 3.979, 3.976" in ex8 and "4.389, 3.988, 3.984" in ex8
    assert "4.454, 4.007, 3.986" in ex8
