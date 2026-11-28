"""Each number chapter 9's prose quotes from a step: the phrase is in the text and the captured
output prints it."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/09-cuda-basics.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    return " ".join((HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").split()[3:])


def both(printed, written, stem):
    assert printed in out(stem), (stem, printed)
    assert written in TEX, written


def test_compiled():
    both("Used 10 registers, used 0 barriers", "ten registers a thread", "s02_vector_add")
    both("Used 10 registers", "to the same ten registers", "s04_no_bounds_check")
    both("Used 12 registers", "12 registers.", "s06_grid2d")
    both("Used 9 registers, used 1 barriers, 1024 bytes smem", "9 registers, one barrier",
         "s10_reduce_shared")
    both("Used 14 registers, used 1 barriers, 32 bytes smem", "14 registers instead of 9",
         "s15_shuffle")
    both("Used 70 registers", "in 70 registers", "s18_spill")
    both("196 bytes spill stores", "196 bytes per thread", "s19_maxrreg")
    both("occupancy 37.5%", "from 37.5\\,\\% to 100\\,\\%", "s19_maxrreg")
    both("release 13.3", "nvcc 13.3", "s01_version")
    both("2 errors detected", "two errors", "s20_compile_error")


def test_counted():
    both("simt_efficiency 0.992", "\\approx 0.992$", "s03_on_gpusim")
    both("global_load_sectors 250", "250 sectors", "s03_on_gpusim")
    both("thread 232 of block 3: x[1000]", "thread 232 of block 3", "s05_no_bounds_gpusim")
    both("5376 threads for 3500 elements", "1,876 threads outside", "s07_grid2d_gpusim")
    assert round(1876 / 5376 * 100) == 35 and 5376 - 3500 == 1876
    both("global_efficiency 0.797", "80\\,\\%", "s07_grid2d_gpusim")
    both("barriers 36", "36 barriers for 4 blocks", "s11_reduce_gpusim")
    both("sum 500500 (exact 500500), races 508", "508 races", "s12_no_barrier")
    both("thread 38 of block 0 read it", "Thread 38 reads", "s12_no_barrier")
    both("warp_instructions 948", "948 warp instructions instead of 1,332",
         "s16_shuffle_gpusim")
    assert round((1 - 948 / 1332) * 100) == 29 and "29\\,\\% fewer" in TEX
    both("threads 128-255 exited", "threads 128 to 255 skip it", "s14_divergent_gpusim")


def test_published_arithmetic():
    both("copies / kernel : 49 times", "49 times as long", "s09_transfer_bytes")
    both("copies 98.0%", "98\\,\\% of the minimum time", "s09_transfer_bytes")
    both("copies 33.0%", "fall to a third", "s09_transfer_bytes")
    assert "31.5 GB/sec" in TEX and "1,555 GB/s" in TEX


def test_sass_reading():
    text = (HERE / "outputs" / "s17_ptx.txt").read_text(encoding="utf8")
    ptx = text.split("== SASS")[0].split("== PTX of saxpy (body)\n")[1].splitlines()
    body = [x for x in ptx if not re.match(r"\s*(\.reg|\{|\}|\$L)", x)]
    sass = text.split("== SASS of saxpy\n")[1].splitlines()
    assert len(body) == 20 and len(sass) == 16 and "20 PTX instructions and 16 SASS" in TEX
    assert any("c[0x0][0x160]" in x and "ISETP" in x for x in sass)
    assert any("FFMA" in x and "c[0x0][0x164]" in x for x in sass)
