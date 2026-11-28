"""Each number chapter 13's prose quotes from a run: the phrase is in the text and the captured
output prints it, or follows from what it prints; orderings the text draws from the captures
hold in them."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/13-quantised-and-sparse-operations.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
MIB = 1 << 20


def out(stem):
    lines = (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]
    return " ".join(" ".join(lines).split())


def ms(stem):
    return [float(x) for x in re.findall(r"([\d.]+) ms", out(stem))]


def both(printed, written, stem):
    assert printed in out(stem), (stem, printed)
    assert written in TEX, written


def gbs(mib, t):
    return f"{mib * MIB / t / 1e6:.1f}~GB/s"


def test_int8_scalar_and_vector():
    both("x2.07", "only 2.07 times faster", "s02_int8_dot")
    both("largest error 4.710 against largest output 351.7", "4.710 on outputs of up to 351.7",
         "s02_int8_dot")
    tf, tq = ms("s02_int8_dot")
    assert gbs(256, tf) == "7.4~GB/s" and "in 36.1~ms, 7.4~GB/s" in TEX
    both("4.0 ms, 0 of 8192 rows wrong", "in 4.0~ms, 16.8~GB/s", "s04_maddubs")
    t4 = ms("s04_maddubs")[0]
    assert gbs(64, t4) == "16.8~GB/s" and f"{tq / t4:.2f} times faster" == "4.35 times faster"
    assert "8192 of 8192 rows wrong" in out("s04_maddubs") and "all 8,192 rows are wrong" in TEX
    both("x up to 255: 3.4 ms, 0 of 8192", "10\\,\\% faster, at 3.6~ms", "s05_vnni")
    assert round(1 - ms("s05_vnni")[0] / t4, 2) == 0.10


def test_formats():
    rows = [[float(x) for x in re.findall(r"([\d.]+) ms", line)]
            for line in (HERE / "outputs/s06_formats.txt").read_text().splitlines()[1:]]
    both("(x4.08)", "4.08 and 8.19 against 4 and 8", "s06_formats")
    both("(x5.21)", "still 5.21 and 6.07 times", "s06_formats")
    assert "(x8.19)" in out("s06_formats") and "(x6.07)" in out("s06_formats")
    predicted = [11.19, 2.80, 1.40]
    assert all(0.75 < p / t < 0.85 for p, t in zip(predicted, rows[0], strict=True))
    assert "14.15~ms against 11.19" in TEX and "1.73 against 1.40" in TEX
    flops = 2 * 8192 * 8192 * 64 / (rows[3][0] / 1e3) / 1e9
    assert round(flops) == 27 and round(100 * flops / 151.1) == 18
    assert "in 316~ms, 27~GFLOP/s, 18\\,\\%" in TEX
    assert f"{rows[3][1] / rows[3][2]:.2f}" == "1.16" and "only 1.16 times faster" in TEX
    assert all(3 < b[0] / a[0] < 4.5 for a, b in list(zip(rows[1:], rows[2:], strict=False))[1:])


def test_sparse():
    text = out("s09_csr")
    both("CSR / dense 1.15", "CSR is 1.15 times slower", "s09_csr")
    assert "CSR / dense 0.62" in text and "CSR / dense 0.23" in text
    assert "0.62 of dense at 75\\,\\%, 0.23 at 90\\,\\%" in TEX
    dense = [float(x) for x in re.findall(r"dense +([\d.]+) ms", text)]
    assert gbs(128, sum(dense) / len(dense)) == "18.7~GB/s" and "7.2~ms whatever" in TEX
    d90, c90 = [float(x) for x in re.findall(r"90.0%: dense +([\d.]+) ms, CSR +([\d.]+)", text)[0]]
    assert f"{d90 / c90:.1f}" == "4.4" and "1.07 times the dense kernel's" in TEX
    both("instructions CSR / dense 1.07", "is 4.4 times faster", "s10_csr_why")
    both("sparse / dense 1.76", "1.76 times slower than the dense one", "s11_two_four")
    td, ts = ms("s11_two_four")
    assert gbs(256, td) == "20.9~GB/s" and gbs(136, ts) == "6.3~GB/s"
    assert "136~MiB against 256" in TEX and f"{256 / 136:.2f}" == "1.88"
