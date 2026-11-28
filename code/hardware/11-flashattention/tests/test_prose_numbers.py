"""Each number chapter 11's prose quotes from a step: the phrase is in the text and the captured
output prints it."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/11-flashattention.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split()[3:])


def both(printed, written, stem):
    assert printed in out(stem), (stem, printed)
    assert written in TEX, written


def test_exact():
    both("130.0 MiB; the T x T matrices are 98.5%", "of which the $T \\times T$ matrices are 98.5",
         "s01_standard")
    both("largest relative gap 1.6e-15", "$1.6 \\times 10^{-15}$", "s03_rescale_proof")
    both("32 x 64: float32, max |difference| from s01 in float64 3.5e-07", "$3.5 \\times 10^{-7}$",
         "s04_tiled")
    both("s01 itself in float32: 3.9e-07", "against $3.9 \\times 10^{-7}$", "s04_tiled")
    both("scores x 0.01: max |difference| 2.4e-03", "$2.4 \\times 10^{-3}$", "s05_no_rescale")
    both("scores x 1.00: max |difference| 1.8e+00", "are off by 1.8", "s05_no_rescale")
    both("-117.7, m from 0 : 64 rows nan", "every row is NaN at $-118$", "s06_zero_init")
    both("4224 numbers; S and P would be 32768", "4,224 numbers kept instead of 32,768",
         "s12_backward")
    both("128 rows wrong", "128 rows are, from row 16 on", "s14_skip_off_by_one")
    both("first wrong rows [16, 17, 18, 19]", "from row 16 on", "s14_skip_off_by_one")


def test_counted():
    both("T 4096: standard 130.0 MiB, flash 34.7 MiB, ratio 3.7", "3.7 times less traffic",
         "s07_traffic_model")
    both("total : 118784 bytes, 29696 elements", "move 29,696 elements", "s08_gpusim_standard")
    both("15360 elements", "15,360 elements, exactly the model's count", "s09_gpusim_flash")
    both("races 0", "no race", "s09_gpusim_flash")
    both("1024 tiles, 496 skipped, 32 masked; 51.6% visited", "51.6\\,\\% of the tiles",
         "s13_causal")
    both("'computed': 28, 'masked': 8, 'skipped': 28", "computed whole: 28", "s13_causal")
    both("FlashAttention-2: 4 blocks, 10304 elements moved, 10560 warp instructions",
         "10,304 elements moved instead of 15,360", "s15_fa2")
    both("Algorithm 1: 1 blocks, 15360 elements moved, 11296 warp instructions",
         "6.5\\,\\% fewer warp instructions", "s15_fa2")


def test_compiled():
    both("Used 167 registers, used 1 barriers, 16384 bytes smem", "167 registers a thread, 16,384",
         "s10_tile")
    both("uses too much shared data (0x20000 bytes, 0xc000 max)", "names 0xc000 bytes",
         "s11_tile_too_big")
