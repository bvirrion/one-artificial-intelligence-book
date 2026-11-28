"""Each number chapter 3's prose quotes from a run: the phrase is in the text and the printed number agrees. Every
output is counted or computed, so the checks are exact."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/03-gpu-architecture.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


def test_counts_quoted():
    assert "thread_instructions   768" in out("s01_first_kernel") and "768 thread instructions" in TEX
    assert "SIMT efficiency 0.75" in out("s03_divergence")[1] and "= 0.75" in TEX
    row8 = out("s04_coalesced")[4].split()
    assert row8[:4] == ["8", "32", "1024", "32"] and row8[-1] == "12.5%" and "moves 32 sectors, 1\\,024 bytes" in TEX
    assert "5 sectors a request,  80.0%" in out("s05_misaligned")[1] and "straddle five sectors" in TEX
    assert "store sectors 4096" in out("s06_shared_transpose")[0] and "from 4\\,608 sectors to 1\\,024" in TEX
    assert "wavefronts 4224" in out("s07_banks")[0] and "4\\,224 wavefronts against 256" in TEX


def test_published_arithmetic_quoted():
    occ = out("s08_occupancy")
    assert occ[-1].split()[:4] == ["32", "96", "1", "8"] and "at 96\\,KiB only one" in TEX
    little = out("s09_littles_law")
    assert little[0].startswith("latency 206 ns: 312 KiB") and "2,961 bytes per SM" in little[0]
    assert "23.1 warps" in little[1] and "5.8 warps" in little[2] and "46 warps" in little[3] and "69 warps" in little[4]
    assert "the chip must have 312\\,KiB" in TEX and "at three times 69" in TEX
    launches = out("s10_launches")
    assert "0.13 us" in launches[2] and "8.9 us" in launches[2] and "0.09 us" in launches[3]
    dqn = out("s11_batched_matmul")
    assert dqn[1].split()[1] == "26,880" and "1.4 ns" in dqn[1] and "is 26\\,880 FLOPs" in TEX
    assert dqn[3].split()[3] == "20.9" and "reaches 21 FLOPs a byte" in TEX
    dec = out("s12_decode")
    assert "3.44 MB" in dec[0] and "12.5 FP32" in dec[1] and "2209 ns" in dec[2] and "88 ns" in dec[2]
    assert "takes 2.2 microseconds" in TEX and "the arithmetic 88 nanoseconds" in TEX
