"""Each number chapter 12's prose quotes from a run: the phrase is in the text and the captured
output prints it; orderings the text draws from the captures hold in them."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/12-matrix-multiply-kernels.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    lines = (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]
    return " ".join(" ".join(lines).split())


def rates(stem):
    return [float(x) for x in re.findall(r"([\d.]+) GFLOP/s", out(stem))]


def both(printed, written, stem):
    assert printed in out(stem), (stem, printed)
    assert written in TEX, written


def test_orders_and_blocking():
    both("3.19 GFLOP/s", "3.19~GFLOP/s at $n = 512$", "s01_naive")
    both("0.92 GFLOP/s", "from 0.92 to 7.78~GFLOP/s", "s02_orders")
    assert max(rates("s02_orders")) == 7.78 and min(rates("s02_orders")) == 0.92
    both("L1 misses 1.008", "misses L1 about once per multiply-add", "s03_orders_counted")
    both("L1 misses 0.063", "once every sixteen", "s03_orders_counted")
    blocked = rates("s04_blocked")
    assert blocked[0] == max(blocked) and "no tile size beats the unblocked loop" in TEX
    vec = rates("s05_vectorised")
    assert vec[0] == 29.52 and "29.52~GFLOP/s" in TEX
    assert vec[5] > vec[0] and vec[12] > vec[7] and vec[1] < vec[0]
    assert round(vec[5] / vec[0] - 1, 2) == 0.11 and round(vec[12] / vec[7] - 1, 2) == 0.85
    assert "by 11\\,\\% at $n = 1{,}024$ and by 85\\,\\% at $2{,}048$" in TEX
    small = rates("s06_fits_in_l2")
    assert all(r < small[0] for r in small[1:5]) and "blocking buys nothing" in TEX


def test_micro_kernel_and_edges():
    both("128.76 GFLOP/s", "128.76~GFLOP/s at $n = 1{,}024$, 85\\,\\% of the peak",
         "s07_microkernel")
    assert round(128.76 / 151.1, 2) == 0.85
    assert out("s08_no_edges").count("WRONG") == 2 and "right at $n = 960$" in TEX


def test_ladder_and_blas():
    ladder = out("s11_ladder")
    both("0.9 GFLOP/s", "0.9~GFLOP/s on one core", "s11_ladder")
    both("134.4 GFLOP/s", "134.4~GFLOP/s", "s11_ladder")
    assert round(134.4 / 0.9, -1) == 150 and "150-fold" in TEX
    assert "0.6% of peak" in ladder and "97.5% of peak" in ladder
    assert "from 0.6\\,\\% of the peak to 97.5\\,\\%" in TEX
    both("scipy-openblas 0.3.29", "OpenBLAS 0.3.29 in numpy", "s10_blas")
    blas = rates("s10_blas")
    assert min(blas) >= 130.5 and max(blas) <= 146.5 and "131 to 146~GFLOP/s" in TEX


def test_shapes_and_first_call():
    both("0.62 us a call, 0.21 GFLOP/s", "0.62 microseconds, at 0.21~GFLOP/s", "s12_small_shapes")
    r = rates("s12_small_shapes")
    assert round(r[-1] / r[-2]) == 5 and "runs five times faster" in TEX
    times = [float(x) for x in re.findall(r": +([\d.]+) ms", out("s13_transposed"))]
    assert times[3] > 100 * times[0] and "more than a hundred times" in TEX
    both("ratio 1.84", "up to 1.84 times slower", "s09_first_call")
    first = out("s09_first_call")
    assert "ratio 1.10" in first and "adds 10\\,\\% to 119~ms" in TEX and "118.72 ms" in first


def test_gpu_view():
    both("64.0 FLOP per byte", "64 FLOPs per byte for a $128 \\times 128$ block tile",
         "s14_gpu_view")
    both("1365 FLOP per byte", "1,365 FLOPs per byte", "s14_gpu_view")
    both("2.18 FLOP per byte", "2.18 FLOPs per byte", "s14_gpu_view")
