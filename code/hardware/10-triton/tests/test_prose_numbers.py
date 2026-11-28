"""Each number chapter 10's prose quotes from a step: the phrase is in the text and the captured
output prints it."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/10-triton.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split()[3:])


def both(printed, written, stem):
    assert printed in out(stem), (stem, printed)
    assert written in TEX, written


def test_interpreted():
    both("programs: 4, equal to torch: True", "The grid has 4 programs", "s01_add")
    both("mask: [ True True False False]", "switches off 10 and 11", "s02_programs")
    both("now hold: [-2.0]", "their sum, $-2$", "s03_no_mask")
    both("max |difference| 2.4e-07", "within $2.4 \\times 10^{-7}$", "s04_softmax")
    both("89.0: 1 nan, 999 zeros", "one NaN and 999 zeros", "s05_no_max")
    both("arange's range must be a power of 2", "must be a power of two", "s06_arange_error")
    both("grid 3 x 3 programs, K in 5 steps; max |difference| from torch 9.5e-06",
         "within $9.5 \\times 10^{-6}$", "s07_matmul")


def test_counted():
    both("needs 2 rows of A and 16 columns of B: 18 panels", "18 bands in row-major order",
         "s08_grouped")
    both("4 rows of A and 8 columns of B: 12 panels", "12 grouped", "s08_grouped")
    both("16.00 GiB loaded", "streams 16~GiB", "s11_autotune")
    both("the model's choice: 256x128x32", "picks $256 \\times 128 \\times 32$", "s11_autotune")
    assert out("s11_autotune").count("candidate") == 5 and "six candidates to five" in TEX


def test_compiled():
    both("4 warps, 28 registers a thread", "28 and 27 registers", "s09_compile")
    both("27 registers a thread, 16 bytes shared", "16 bytes of shared memory", "s09_compile")
    both("16 global loads, 8 global stores", "8 loads from each input and 8 stores", "s09_compile")
    both("255 registers, 2576 B stack, 384.0 KiB shared", "that is 384~KiB", "s10_block_sizes")
    assert "2,576 bytes a thread" in TEX
    both("EXCEEDS 163 KiB", "more than the 163~KiB", "s10_block_sizes")
    both("default to: tf32", "defaults to TF32", "s10_block_sizes")
    assert out("s10_block_sizes").count("copies: True") == 4
