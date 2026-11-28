"""Each number chapter 5's prose quotes from a run: the phrase is in the text and the captured output
prints it. Measured outputs are also checked for the orderings the text relies on."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/05-memory-bandwidth-and-arithmetic-intensity.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


def nums(line):
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", line)]


def test_two_kernels():
    gelu, matmul = out("s01_two_kernels")
    assert nums(gelu)[0] > 2 * nums(matmul)[0]  # the GELU is slower despite 32 times fewer FLOPs
    assert "134.8 GFLOP/s" in matmul and "1.4 GFLOP/s" in gelu and "11.3 GB/s" in gelu
    assert "134.8 billion FLOPs a second" in TEX and "moves 11.3\\,GB/s" in TEX


def test_roofs():
    stream, small = out("s02_stream"), out("s03_small_arrays")
    assert "24.0 GB/s" in stream[3] and "136.6 GB/s" in small[3]
    assert nums(small[3])[-1] > 4 * nums(stream[3])[-1]
    assert "the triad's 24.0\\,GB/s" in TEX and "136.6\\,GB/s for the triad, 5.7 times" in TEX
    peak = out("s04_peak")
    rates = [nums(line)[1] for line in peak]
    assert rates == sorted(rates) and rates[-1] > 6 * rates[0]
    assert "19.5 GFLOP/s" in peak[0] and "151.1 GFLOP/s" in peak[4] and "151.1\\,GFLOP/s" in TEX
    assert "ridge 6.30" in out("s05_balance")[0] and "do 6.3 FLOPs" in TEX


def test_intensity_counted():
    rows = out("s06_intensity")
    assert "170.667 FLOP/byte" in rows[6] and "0.125 FLOP/byte" in rows[5] and "0.875" in rows[4]


def test_roofline_and_prediction():
    table = {line[:13].strip(): line[13:].split() for line in out("s08_predict")[2:]}
    ratio = {k: float(v[-1]) for k, v in table.items()}
    assert ratio["triad, in L2"] < 0.5 and ratio["LayerNorm"] > ratio["softmax"] > 1.3
    assert ratio["GELU"] > 1.3 and 0.8 < ratio["triad"] < 1.2 and 0.8 < ratio["matmul 2048"] < 1.25
    assert max(ratio, key=lambda k: ratio[k]) == "LayerNorm"
    shares = {line[:13].strip(): line.split()[-1] for line in out("s07_roofline")[2:]}
    assert shares["triad"] == "106%" and "at 106\\,\\% of it" in TEX
    assert "matmul 512" in shares and shares["matmul 512"] == "97%"


def test_chain_and_mfu():
    measured, compulsory, every = out("s09_unfused")
    assert "52.2 ms" in measured and "11.2 ms" in compulsory and "50.3 ms" in every
    assert nums(compulsory)[-1] > 3 and 0.85 < nums(every)[-1] < 1.2
    assert "It takes 52.2\\,ms" in TEX and "predicts 50.3\\,ms" in TEX
    head, plain, again, ratio = out("s11_mfu")
    assert "239,206,400" in head and "MFU 42.3%" in plain and "MFU 30.6%" in again and "HFU 38.5%" in again
    assert nums(again)[0] > nums(plain)[0]
    assert "1.38" in ratio and "1.26" in ratio and "1.38 against 1.26" in TEX


def test_accelerators():
    rows = out("s10_accelerators")
    assert "0.5% of peak" in rows[1] and "31.3% of peak" in rows[3] and "1820.4 FLOP/byte" in rows[4]
