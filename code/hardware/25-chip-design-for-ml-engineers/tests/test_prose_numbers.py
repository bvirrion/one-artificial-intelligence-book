"""The numbers chapter 25's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here. Every step is exact or counted."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/25-chip-design-for-ml-engineers.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_simulation_and_narrow_accumulator():
    assert "64 dot products of 16 pairs: 64 equal" in out("s01") and "All 64 dot products equal Python's" in TEX
    s02 = out("s02")
    assert "16 dot products of 64 pairs: 8 equal" in s02 and "off by 2^16" in s02 and "8 of 16 on full-range" in TEX
    assert 16 * 49 == 784 and "is 784" in TEX and 64 * 2**14 == 2**20


def test_lint_and_gates():
    s03 = out("s03")
    assert "Operator ADD expects 32 bits" in s03 and "UNOPTFLAT" in s03 and s03.endswith("exit status 1")
    assert "with exit status 1" in TEX
    s04 = out("s04")
    assert "4 x 4 bits: 64 gates" in s04 and "8 x 8 bits: 320 gates" in s04 and "65,536 of 65,536 right" in s04
    assert "Every one of the 65,536 products" in TEX and "64 and 320 gates" in TEX
    s05 = out("s05")
    assert "mult.v: 1408 gates" in s05 and "16 x 16 bits: 20000 pairs, 0 wrong" in s05 and "1,408 gate" in TEX
    s06 = out("s06")
    assert "gates grow as width^2.22" in s06 and "0.227 of a 16-bit one: 4.4 of them" in s06
    assert "fits a power of 2.22" in TEX and "0.227 of a 16-bit one: 4.4 of them" in TEX


def test_depth_pipeline_coverage_placement():
    s07 = out("s07")
    assert "8 320 40 | 24 + 27 44" in s07 and "16 1408 88 | 56 + 59 152" in s07
    assert "40 at 8 bits, 88 at 16" in TEX and "stages of 56 and 59 gates" in TEX and "152 flip-flops" in TEX
    assert f"{88 / 59:.2f}" == "1.49" and "about 1.5 times faster" in TEX
    s08 = out("s08")
    assert "cycle 1: in a 1, b 2, en 1; acc 0" in s08 and "cycle 2: in a 3, b 4, en 1; acc 2" in s08
    assert "mac_pipe.v: lint clean" in s08 and "64 dot products of 16 pairs: 64 equal" in s08
    s09 = out("s09")
    assert "largest |partial sum| 56,450, 17 bits; pairs (-128, -128): 0" in s09
    assert "simulator -2,147,467,264, Python 2,147,500,032, off by 2^32" in s09
    assert "was 56,450, a 17-bit number" in TEX and "$-2{,}147{,}467{,}264$" in TEX
    assert 131073 * 2**14 == 2**31 + 2**14 == 2147500032
    s10 = out("s10")
    assert "random, mean of 100 HPWL 371.8" in s10 and "greedy HPWL 161 56.7% shorter" in s10
    assert "simulated annealing HPWL 149 59.9%" in s10 and "+8.1% wirelength" in s10
    assert "56.7\\,\\% shorter than the random mean" in TEX and "8.1\\,\\% longer than annealing's" in TEX
    assert "by 11 to 20\\,\\%" in TEX
