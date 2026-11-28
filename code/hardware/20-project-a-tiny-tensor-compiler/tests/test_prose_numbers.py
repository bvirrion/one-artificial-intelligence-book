"""The numbers chapter 20's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here. s11, s12 and s14 are
measured and checked by their order and by what the prose says of them."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/20-project-a-tiny-tensor-compiler.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_exact():
    s02 = out("s02")
    assert "gelu_bias: 2 operations" in s02 and "allocated 16 MB, moved 32 MB" in s02
    assert "chain8: 8 operations" in s02 and "allocated 64 MB, moved 144 MB" in s02
    assert "moves 32~MB" in TEX and "allocates 64~MB and moves 144~MB" in TEX
    assert "rejected, x + a vector of 4: cannot broadcast (4, 8) with (4,)" in out("s03")
    assert "chain8: 8 operations in 1 group" in out("s04")
    assert "v2 = load b[i1]" in out("s05") and "store t5[i0*8 + i1] = v7" in out("s05")
    assert "error: 'exp' cannot be used as a function" in out("s07")
    s08 = out("s08")
    assert "column (4, 1) largest difference 2.2e+00" in s08
    s09 = out("s09")
    assert "136 broadcast a column across rows, 69 on the way to the output" in s09
    assert "correct indexing: 1851 kernels, 0 graphs disagree" in s09
    assert "wrapped indexing: 1851 kernels, 69 graphs disagree, the first is graph 1:" in s09
    assert "1,851 kernels" in TEX and "other 67 graphs" in TEX
    s10 = out("s10")
    assert "largest difference 1.3e-15" in s10 and "compiled 262 kB in 1 kernel" in s10
    assert "interpreter 786 kB in 3 arrays" in s10 and "262~kB" in TEX and "786~kB" in TEX
    s13 = out("s13")
    for row in ("gelu_bias 16.00 8.00 32.01 16.01 0.500", "chain8 64.00 8.00 144.00 24.00 0.167",
                "rowsum 16.01 0.01 40.01 8.01 0.200", "linear 0.79 0.26 2.88 1.84 0.636"):
        assert row in s13


def test_measured():
    rows = dict((m[0], [float(v) for v in m[1:]]) for m in re.findall(
        r"(gelu_bias|chain8|rowsum) +([\d.]+) +([\d.]+) +([\d.]+) +([\d.]+) +(\d+) +([\d.]+)",
        out("s11")))
    for name, (interp, _, tanh, exp, _, speedup) in rows.items():
        assert exp < interp and exp <= tanh, name
        assert f"{speedup:.2f}" in TEX
    assert rows["gelu_bias"][2] > rows["gelu_bias"][0]           # the tanh form loses
    s12 = out("s12")
    assert "compile counted in every call: speedup 0.06" in s12 and "0.06" in TEX
    assert re.search(r"left out of one call: speedup 2\.39", s12) and "2.39" in TEX
    s14 = out("s14")
    ratios = [float(r) for r in re.findall(r"[\d,]+ +[\d.]+ +[\d.]+ +([\d.]+)", s14)]
    assert len(ratios) == 3 and all(r > 1 for r in ratios)
