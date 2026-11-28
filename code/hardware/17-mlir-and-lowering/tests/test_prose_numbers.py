"""The numbers chapter 17's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/17-mlir-and-lowering.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_levels():
    s01 = out("s01")
    for level, n in (("Python", 8), ("TTIR", 23), ("TTGIR", 24), ("LLVM IR", 119), ("PTX", 360),
                     ("SASS", 77)):
        assert f"{level} {n} lines" in s01, level
    assert "23 lines of one MLIR dialect, 24 of another, 119 of LLVM IR, 360 of PTX and 77 SASS" in TEX


def test_mlir():
    assert "by dialect: {'stablehlo': 19, 'func': 1}" in out("s02") and "block of 20 operations" in TEX
    s03 = out("s03")
    assert "canonicalize: 7 -> 7" in s03 and "cse : 7 -> 5" in s03 and "7 operations became 5" in TEX
    assert "canonicalize: 10 -> 5" in s03 and "10 operations become 5" in TEX
    assert "arith.constant 6.000000e+00" in s03 and "arith.constant 0.000000e+00" in s03
    assert "requires the same shape for all operands and results" in out("s04")


def test_triton():
    s05 = [line for line in (HERE / "outputs/s05_ttir.txt").read_text(encoding="utf8").splitlines()[1:]]
    assert len(s05) == 19 and "19 operations" in TEX
    s06 = out("s06")
    assert "1 x 32 x 4 = 128 elements a pass; 1024 elements: 8 passes, 8 registers a thread" in s06
    assert "element 128: warp 0, lane 0, register 1" in s06 and "8 passes" in TEX
    s07 = out("s07")
    assert "transpose_kernel: 1 convert_layout, 16384 B shared" in s07
    assert "PTX: 32 st.shared, 32 ld.shared, 1 bar.sync" in s07 and "16~KiB" in TEX
    s08 = out("s08")
    assert "LLVM IR: 16 inline-asm loads" in s08 and "16 ld.global, 8 st.global, 8 add.f32" in s08
    s09 = out("s09")
    assert "77 instructions" in s09 and "LDG: 16, 16 predicated" in s09
    assert "FADD: 8, 0 predicated" in s09 and "STG: 8, 7 predicated" in s09
    assert "control flow: @P0 EXIT; EXIT; BRA" in s09 and "7 of the 8 stores" in TEX


def test_xla():
    s10 = out("s10")
    assert "ir-no-opt : 119 lines; vector types none calls ['tanhf']" in s10
    assert "'8': 44" in s10 and "44 times" in TEX
    assert "verdict: XLA did not vectorise the GELU" in out("s11")
