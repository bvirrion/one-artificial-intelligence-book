"""The numbers chapter 24's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here. s03 and s04 are measured; the
rest are counted or modelled and do not change unless the code does."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/24-performance-modelling.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
TEX = re.sub(r"\\omnolink\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_counted_and_roofline():
    s01 = out("s01")
    assert "step 84 935.0 102.9 9.09" in s01 and "AdamW 28" in s01 and "GELU 4 1.6 12.6 0.12" in s01
    big = sum(float(re.search(rf"{k} \d+ ([\d.]+)", s01).group(1))
              for k in ("head", "linear up", "linear down", "query, key, value"))
    assert round(big) == 763 and "hold 763 of the step's 935.0 million FLOPs" in TEX
    assert "84 calls, 935.0 million FLOPs and 102.9~MB" in TEX and "at 9.09 FLOPs per byte" in TEX
    s02 = out("s02")
    assert "compute-bound operators: 26 calls, 6.06 ms" in s02 and "memory-bound operators: 58 calls, 2.35 ms" in s02
    assert "predicted step: 8.40 ms" in s02
    assert "The 26 compute-bound calls take 6.06~ms and the 58 memory-bound ones 2.35~ms" in TEX
    assert "predicts 8.40~ms" in TEX


def test_measured_validation():
    rows = re.findall(r"(\d+ \d+ \d+ \d+ \d+) ([\d.]+) ms ([\d.]+) ms \[[\d.]+, [\d.]+\] ([\d.]+)", out("s03"))
    assert len(rows) == 6
    ratios = sorted(float(r[3]) for r in rows)
    assert f"from {ratios[0]:.2f} to {ratios[-1]:.2f} times" in TEX
    assert f"{ratios[0]:.2f} to {ratios[-1]:.2f} times slower than the roofline" in TEX
    assert rows[0][0] == "64 2 2 16 64" and f"takes {rows[0][2]}~ms" in TEX
    s04 = out("s04")
    u, us = re.search(r"utilisation ([\d.]+), cost per call ([\d.]+) us", s04).groups()
    assert f"share of peak of {u} and a cost of {us}~microseconds per call" in TEX
    fit = [float(x) for x in re.findall(r"([+-][\d.]+)%", s04.split("held out")[0])]
    rms_fit = re.search(r"RMS ([\d.]+)%", s04).group(1)
    held = re.findall(r"\d+ \d+ \d+ \d+ \d+ [\d.]+ ms [\d.]+ ms \[[\d.]+, [\d.]+\] ([+-][\d.]+)%", s04)
    rms_held = re.search(r"held out: ([\d.]+)%", s04).group(1)
    assert f"{rms_fit}\\,\\% RMS, none worse than {max(abs(x) for x in fit)}\\,\\%" in TEX
    assert f"the RMS error is {rms_held}\\,\\%" in TEX and f"predicted {held[0][1:]}\\,\\% too slow" in TEX
    assert held[0].startswith("+") and float(rms_held) > 2 * float(rms_fit)
    assert f"within {max(abs(x) for x in fit)}\\,\\%" in TEX


def test_communication_and_overlap():
    s05 = out("s05")
    for k in ("compute 69.0 ms a step; gradients 3.77 MB", "formula, alpha 50 us 53.5 ms",
              "netsim, one switch 53.5 ms", "two switches 53.8 ms", "two, dealt 212.2 ms",
              "no overlap 122.5 ms", "full overlap 69.0 ms"):
        assert k in s05
    for k in ("gradients are 3.77~MB", "53.8~ms", "takes 212.2~ms", "they add: 122.5~ms", "the longer of the two: 69.0~ms"):
        assert k in TEX
    s06 = out("s06")
    assert "buckets of 1 MB step 98.1 ms, overlap 0.46" in s06 and "a bucket per block step 91.3 ms, overlap 0.58" in s06
    assert "overlap of 0.46, 98.1~ms; a bucket per block reaches 0.58, 91.3~ms" in TEX


def test_parallel_published_and_designs():
    s07 = out("s07")
    assert "t = 2, in a server 101.70 ms 0.49 ms 0.5%" in s07 and "t = 8, across servers 25.43 ms 7.33 ms 28.8%" in s07
    assert "K = 8, M = 8: 46.7% 87.5%" in s07 and "K = 8, M = 128: 5.2% 5.5%" in s07
    for k in ("101.70~ms", "0.49~ms", "25.43~ms", "1.06~ms, 4.2\\,\\%", "7.33~ms, 28.8\\,\\%", "46.7\\,\\%", "5.2\\,\\% at 128"):
        assert k in TEX
    s08 = out("s08")
    assert "1008.0 1008.0 | 52 52.2% | 502.0 500.7 | 102.6" in s08 and "1.7 1.7 | 44 43.9%" in s08
    assert "33.9 days (paper: 34)" in s08 and "83.9 days (paper: 84)" in s08 and "(K-1)/M = 12.3%" in s08
    for k in ("43.9\\,\\% for the printed 44", "500.7 against the printed 502.0", "33.9 and 83.9 days", "102.6~s", "12.3\\,\\%"):
        assert k in TEX
    s09 = out("s09")
    assert "predicted step 95.7 ms" in s09 and "swing 28.9 ms" in s09 and "swing 3.0 ms" in s09
    assert "the step is 95.7~ms" in TEX and "by 28.9~ms" in TEX and "4.7 and 3.0" in TEX
    s10 = out("s10")
    assert "6.71 billion parameters" in s10 and "A by 1.49x" in s10 and "B by 2.00x" in s10 and "B by 1.71x" in s10
    assert "1.49 times faster on A" in TEX and "B still wins by 1.71" in TEX
