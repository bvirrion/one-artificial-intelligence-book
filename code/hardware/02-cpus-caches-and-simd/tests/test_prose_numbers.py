"""Each number chapter 2's prose quotes from a run: the phrase is in the text, and the printed number agrees, exactly
for counted and compiler outputs, within the band the prose's words allow for measured ones."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/02-cpus-caches-and-simd.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
FIG = ROOT / "figdata/hardware/02-cpus-caches-and-simd"


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


def nums(line):
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", line)]


def test_two_orders():
    rows, cols, ratio = out("s01_two_orders")
    assert 8 < nums(rows)[0] < 13 and "The row sum takes about 10\\,ms, 0.6\\,ns an element" in TEX
    assert 9 < nums(ratio)[0] < 17 and "ten to sixteen times as long in our runs" in TEX
    assert rows.split()[-1] == cols.split()[-1]
    assert 5.5 < 64 * 2**20 / (nums(rows)[0] * 1e-3) / 1e9 < 7.5 and "64\\,MiB in 10\\,ms is 6\\,GB/s" in TEX


def test_caches_reported():
    text = "\n".join(out("s02_caches"))
    assert "L1 Data            48K, 12-way, 64-byte lines,    64 sets" in text
    assert "L2 Unified       2048K, 16-way" in text and "L3 Unified      24576K, 12-way" in text
    assert "The laptop's L1 has 64 sets of 12 ways, its L2 2\\,048 sets of 16, its L3 32\\,768 sets of 12" in TEX


def latency():
    return {int(nums(line)[0]): nums(line)[1:] for line in out("s04_sequential_chase")}


def test_latency_steps():
    chase = {int(nums(line)[0]): nums(line)[1] for line in out("s03_chase")}
    assert all(1.0 <= chase[k] <= 1.5 for k in (4, 8, 16, 32)) and "about 1.2\\,ns up to 32\\,KiB" in TEX
    assert all(3 <= chase[k] <= 5.5 for k in (64, 128, 256, 512, 1024)) and "3 to 5\\,ns up to 1\\,MiB" in TEX
    assert all(7 <= chase[k] <= 70 for k in (2048, 4096, 8192, 16384)) and "8 to 60\\,ns from 2 to 16\\,MiB" in TEX
    assert all(120 <= chase[k] <= 170 for k in (32768, 65536, 131072, 262144))
    assert "130 to 155\\,ns from 32\\,MiB on" in TEX and 100 < chase[262144] / chase[4] < 140
    seq = latency()
    assert seq[262144][1] < 7 and 25 < seq[262144][0] / seq[262144][1] < 40
    assert "it reports about 5\\,ns a load, thirty times less" in TEX


def test_stride():
    p = {int(nums(line)[0]): nums(line)[2] for line in out("s05_stride")[:-1]}
    assert all(9 < p[k] < 14 for k in (32, 64, 128, 256)) and p[4] > 1.8 * p[64] and p[1024] < 0.6 * p[64]
    assert "it reaches about 11\\,ms" in TEX and 21 < 256 * 2**20 / (p[64] * 1e-3) / 1e9 < 29


def test_counts():
    sim = out("s06_cachesim")
    assert "65,536 lines read" in sim[4] and "1,048,576 lines read" in sim[9]
    assert "65\\,536 lines, the matrix's 4\\,MiB once" in TEX and "The matrix crosses the memory bus 16 times" in TEX
    assert 32 * 16 == 512 and 4096 // 64 == 64 and "fall in only 32 of them" in TEX


def test_padded_and_simd():
    p = nums(out("s08_padded")[1])
    assert 0.38 < p[-1] < 0.67 and "about twice as fast in our runs" in TEX
    row = nums(out("s01_two_orders")[0])[0]
    assert 4 < p[1] / row < 11 and "still several times slower than the row sum" in TEX
    simd = out("s09_simd")
    assert "vfmadd213ps" in simd[10] and "add $0x20,%rax" in simd[12] and "add $0x1,%rax" in simd[5]
    assert 4.5 < nums(simd[0])[1] / nums(simd[8])[2] < 8 and "the loop ran about six times faster" in TEX.lower()
    fs = out("s10_sum")
    assert sum("vaddss" in line for line in fs) == 8 and any("vaddps (%rax),%ymm0,%ymm0" in line for line in fs)
    slow, fast = (line for line in fs if "ns a call" in line)
    assert 6.5 < nums(slow)[2] / nums(fast)[2] < 10 and "runs eight times faster" in TEX
    alias = out("s11_alias")
    assert "loop versioned for vectorization because of possible aliasing" in alias[0]
    assert nums(alias[6])[-1] / nums(alias[5])[-1] > 45 and "more than fifty times slower" in TEX
    intr = out("s12_intrinsics")
    assert 3.3 < nums(intr[2])[0] < 5 and "about four times faster than the plain loop" in TEX
    assert intr[0].split()[-1] == intr[1].split()[-1]
    assert out("s13_aligned") == ["x at a multiple of 32:  7", "exit status 139: signal 11, SIGSEGV"]


def test_figure_data():
    rows = list(csv.DictReader((FIG / "measured_latency.csv").open(encoding="utf8")))
    assert float(rows[-1]["random_ns"]) > 20 * float(rows[-1]["address_ns"])
    stride = {int(r["stride"]): float(r["ms_pass"]) for r in csv.DictReader((FIG / "measured_stride.csv").open())}
    assert stride[1024] < stride[64] < stride[4]
