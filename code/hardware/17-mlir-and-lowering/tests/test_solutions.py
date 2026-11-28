"""The numbers chapter 17's solutions quote, all exact: compiled code and MLIR transformations
are the same on any machine with these versions, and nothing is timed."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/17-mlir-and-lowering.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def one_core():
    """XLA's CPU backend splits loops into parallel calls when it sees several cores."""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                         capture_output=True, text=True, check=True,
                         env=dict(os.environ, JAX_PLATFORMS="cpu"), preexec_fn=one_core).stdout
    return " ".join(out.split())


def test_kernels():
    ex1 = run("ex1_block_sizes")
    for row in ("BLOCK 128, 4 warps: sizePerThread 1, 1 elements a thread; SASS 19 instructions, 2 LDG",
                "BLOCK 1024, 1 warps: sizePerThread 1, 32 elements a thread; SASS 300 instructions, 64 LDG",
                "BLOCK 1024, 4 warps: sizePerThread 1, 8 elements a thread; SASS 77 instructions, 16 LDG",
                "BLOCK 1024, 8 warps: sizePerThread 1, 4 elements a thread; SASS 44 instructions, 8 LDG",
                "BLOCK 4096, 4 warps: sizePerThread 1, 32 elements a thread; SASS 327 instructions, 64 LDG"):
        assert row in ex1, row
    assert "300 to 327 instructions" in SOL
    ex2 = run("ex2_dialects")
    assert "ttir : {'arith': 5, 'tt': 15}" in ex2 and "ttgir: {'arith': 5, 'tt': 15}" in ex2
    assert "call 26, getelementptr 24" in ex2 and "fadd 8" in ex2
    ex4 = run("ex4_alignment")
    assert "no hints: sizePerThread = [1]; PTX 0 ld.global.v4 of 16 loads; SASS 77 instructions" in ex4
    assert "aligned : sizePerThread = [4]; PTX 4 ld.global.v4 of 4 loads; SASS 39 instructions" in ex4
    assert "LDG.E.128" in ex4 and "39 instructions instead of 77" in SOL


def test_mlir():
    ex3 = run("ex3_verifier")
    assert "use of undeclared SSA value name" in ex3 and "block with no terminator" in ex3
    assert "must be signless-integer-like, but got 'f32'" in ex3
    ex5 = run("ex5_folding")
    folded = re.findall(r"(\S+ \S+ \S+) : folded", ex5)
    kept = re.findall(r"(\S+ \S+ \S+) : kept", ex5)
    assert folded == ["x * 1.0", "x + -0.0", "x / 1.0", "i * 0", "i - i"], folded
    assert kept == ["x * 0.0", "x + 0.0", "x - x"], kept


def test_layouts_and_xla():
    ex6 = run("ex6_transpose_load")
    assert ex6.count("1 convert, 16384 B shared, SASS 186 instructions, 32 LDG, 32 STS, 1 BAR") == 2
    ex7 = run("ex7_shared_sizes")
    for b, tile, shared in ((16, 1, 1), (32, 4, 4), (64, 16, 16), (128, 64, 64), (256, 256, 64)):
        assert f"B {b}: tile {tile} KiB, shared {shared} KiB" in ex7
    ex8 = run("ex8_vector_width")
    assert "prefer 128 bits: <4 x float> 44" in ex8
    assert "prefer 256 bits: <4 x float> 2, <8 x float> 44" in ex8
    assert "prefer 512 bits: <4 x float> 2, <8 x float> 44" in ex8
    pb = run("pb_one_load")
    assert "TTIR : 2 loads (x and y) for 1024 elements" in pb
    assert "SASS : 16 loads (x and y) for 8 elements" in pb
    assert "ISETP.GE.AND P0" in pb and "setp.lt.s32 %p1" in pb
