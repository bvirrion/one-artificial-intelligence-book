"""What chapter 13's steps claim that holds on any x86-64 machine with AVX2: the int8 and int4
kernels of s06 equal a scalar reference exactly, s04 saturates only on activations above 127,
s05 (where AVX-VNNI exists) never does, the int16 accumulator wraps, and the exact Python steps
print what the text says. Timings are not checked here (test_prose_numbers checks the captures)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
needs_gxx = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")
CPU = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
needs_vnni = pytest.mark.skipif(" avx_vnni" not in CPU, reason="no AVX-VNNI")

HARNESS = r"""
#include <cstdio>
#include <random>
int main() {
    std::mt19937 gen(1);
    std::uniform_int_distribution<int> w8(-127, 127), w4(-8, 7), act(0, 127);
    std::vector<int8_t> w(size_t(R) * K);
    std::vector<uint8_t> p(size_t(R) * K / 2), x(size_t(2) * K);
    std::vector<int32_t> y(size_t(2) * R);
    std::vector<int> w4v(size_t(R) * K);
    for (auto& v : w) v = int8_t(w8(gen));
    for (auto& v : w4v) v = w4(gen);
    for (auto& v : x) v = uint8_t(act(gen));
    for (size_t i = 0; i < p.size(); i++) {            // block of 64: j low, 32 + j high
        size_t blk = i / 32, j = i % 32;
        p[i] = uint8_t((w4v[64 * blk + j] + 8) | (w4v[64 * blk + 32 + j] + 8) << 4);
    }
    int bad = 0;
    i8(w.data(), x.data(), y.data(), 2);
    for (int b = 0; b < 2; b++)
        for (int r = 0; r < R; r += 97) {
            long s = 0;
            for (int k = 0; k < K; k++) s += long(w[size_t(r) * K + k]) * x[size_t(b) * K + k];
            bad += s != y[size_t(b) * R + r];
        }
    i4(p.data(), x.data(), y.data(), 2);
    for (int b = 0; b < 2; b++)
        for (int r = 0; r < R; r += 97) {
            long s = 0;
            for (int k = 0; k < K; k++) s += long(w4v[size_t(r) * K + k]) * x[size_t(b) * K + k];
            bad += s != y[size_t(b) * R + r];
        }
    std::printf("%d\n", bad);
}
"""


def run(exe):
    return subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout


def build(tmp, src, extra=()):
    exe = tmp / src.replace(".", "_")
    subprocess.run(["g++", "-std=c++20", "-O2", *extra, "-o", str(exe), f"steps/{src}"],
                   cwd=HERE, check=True)
    return exe


@needs_gxx
def test_formats_kernels_are_exact(tmp_path):
    src = (HERE / "steps/s06_formats.cpp").read_text().replace("int main()", "int unused_main()")
    (tmp_path / "h.cpp").write_text(src + HARNESS)
    subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(tmp_path / "h"), str(tmp_path / "h.cpp")],
                   check=True)
    assert run(tmp_path / "h").strip() == "0"


@needs_gxx
def test_saturation_and_wrap(tmp_path):
    out = run(build(tmp_path, "s04_maddubs.cpp")).splitlines()
    assert out[0].endswith(" 0 of 8192 rows wrong") and not out[1].endswith(" 0 of 8192 rows wrong")
    acc = run(build(tmp_path, "s03_int16_acc.cpp")).splitlines()
    assert acc[0].endswith("never wrong") and "first wrong after 20 products" in acc[1]


@needs_gxx
@needs_vnni
def test_vnni_never_saturates(tmp_path):
    out = run(build(tmp_path, "s05_vnni.cpp")).splitlines()
    assert all(line.endswith(" 0 of 8192 rows wrong") for line in out)


def py(step):
    return subprocess.run([sys.executable, f"steps/{step}"], cwd=HERE, capture_output=True,
                          text=True, check=True).stdout


def test_exact_steps():
    nib = py("s07_nibbles.py").splitlines()
    assert [line.split()[-1] for line in nib] == ["equal", "equal", "equal", "WRONG"]
    blocks = py("s08_block_scales.py")
    assert "relative RMS error 0.393" in blocks and "relative RMS error 0.114" in blocks
    assert "4.00 op/byte" not in py("s01_bytes.py") and "11.19 ms predicted" in py("s01_bytes.py")
