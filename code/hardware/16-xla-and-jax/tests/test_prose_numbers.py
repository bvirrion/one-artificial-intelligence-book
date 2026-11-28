"""The numbers chapter 16's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/16-xla-and-jax.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def both(in_output, in_tex, stem):
    assert in_output in out(stem), (stem, in_output)
    assert in_tex in TEX, in_tex


def test_exact():
    assert out("s01").count(" = ") == 9 and "nine primitives" in TEX
    both("19 StableHLO operations, 10 of them arithmetic", "nineteen operations, ten of them", "s02")
    both("inside the fusion: 18 ops", "18 operations", "s03")
    both("window={size=32x32", "$32 \\times 32$ tiles", "s03")
    both("primitives alone: 9.44 Mflop, 76.01 MiB", "76.01~MiB", "s04")
    both("compiled whole : 9.44 Mflop, 12.01 MiB, 6.3 times fewer bytes", "6.3 times", "s04")
    both("layer : dot, fusion kLoop fusion of add, broadcast, multiply, tanh",
         "fused the bias and the GELU into one loop", "s06")
    assert out("s07").count("module_N.jit_gelu_sum") == 14 and "Fourteen files" in TEX
    both("Total bytes used: 8392736 (8.00MiB)", "8,392,736 bytes in 10 allocations", "s07")
    both("allocations: 10", "10 allocations", "s07")
    both("programs compiled for 3 calls: 2", "two programs for three calls", "s09")
    both("train: 7 multiplies", "one more multiplication", "s09")
    assert out("s10").endswith("programs so far 4") and "compiled four programs" in TEX
    both("donated: arguments 8 MiB, output 4 MiB, aliased 4 MiB", "8~MiB instead of 12", "s11")
    both("results bit for bit equal on this CPU: True", "equal bit for bit", "s12")


def test_measured():
    s05 = out("s05")
    assert s05.count("8.5 times fewer bytes") == 3 and "8.5" in TEX
    for ratio in ("5.37", "2.00", "3.10"):
        assert f"op by op / jit {ratio}" in s05 and ratio in TEX
    assert "jit 63.250 ms" in s05 and "63.25~ms" in TEX
    assert "op by op 0.050 ms" in s05 and "about 6~$\\mu$s" in TEX
    s08 = out("s08")
    for phrase in ("20 lengths, jit : 20 compilations", "20 floats, traced : 1 compilations",
                   "20 floats, static : 20 compilations", "20 floats, eager : 3 compilations",
                   "a call, static: 38.242 ms", "a call, eager : 0.035 ms",
                   "a call, traced: 0.015 ms", "static / eager: 1084"):
        assert phrase in s08, phrase
    assert "38.242~ms a call against 0.035~ms" in TEX and "1,084 times slower" in TEX
