"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are read as ranges."""
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/09-reducing-communication.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


METHODS = ("all-reduce", "local SGD, H = 8", "top 1 %", "top 1 % + feedback", "8 bits + feedback", "sign",
           "sign + feedback")


def rows(stem, width=19):
    """Method name (the first `width` characters) to the numbers after it."""
    found = {}
    for line in out(stem).splitlines():
        name, rest = line[:width].strip(), line[width:]
        if name in METHODS:
            found[name] = [float(c) for c in re.findall(r"nan|-?\d[\d,]*\.?\d*", rest.replace(",", ""))]
    return found


def test_bytes():
    text = out("s01_bytes")
    assert "37,376 parameters, 149,504 bytes" in text and 4 * 37_376 == 149_504
    assert "224,256 bytes sent per rank per step" in text and 2 * 3 / 4 * 149_504 == 224_256
    assert "validation loss 4.319, 269.1 MB" in text and round(4 * 300 * 224_256 / 1e6, 1) == 269.1
    assert "37\\,376 values, 149\\,504 bytes" in TEX and "224\\,256 bytes printed" in TEX and "269.1\\,MB" in TEX


def test_accumulation_and_local():
    text = out("s02_accumulate")
    assert "difference 2.7e-07" in text and "67.3 MB sent by rank 0, validation loss 4.319" in text
    assert "16.8 MB sent by rank 0, validation loss 4.874" in text
    assert "from 4.319 to 4.874" in TEX and round(4.874 - 4.319, 3) == 0.555 and "loses 0.555" in TEX
    text = out("s03_local_h1")
    assert text.count("validation loss 4.319") == 2 and "difference 6.7e-06" in text and "True" in text
    assert "$6.7 \\times 10^{-6}$" in TEX
    text = out("s04_local_adam")
    assert "4.504" in text and "4.962" in text and "5.9e-01" in text and "up to 0%" in text and "up to 172%" in text
    assert round(4.962 - 4.504, 2) == 0.46 and "4.962 instead of 4.504" in TEX and "172\\,\\%" in TEX
    sweep = {int(h): (float(mb), float(v)) for h, mb, v in re.findall(r"^\s+(\d+)\s+(\S+)\s+(\S+)$", out("s05_local_sweep"), re.M)}
    assert all(4.314 <= sweep[h][1] <= 4.319 for h in (1, 2, 4)) and "4.314 to 4.319" in TEX
    assert sweep[32] == (2.24, 4.375) and sweep[1][0] == 67.28 and "4.375 for 2.24\\,MB instead of 67.28" in TEX
    assert round(4.375 - 4.319, 3) == 0.056 and "0.056 worse" in TEX


def test_compression_bytes_and_losses():
    k = int(0.01 * 37_376)
    assert k == 373 and 3 * 8 * k == 8_952 and round(224_256 / 8_952) == 25
    assert 3 * (4 + 37_376) == 112_140 and 3 * (4 + 37_376 // 8) == 14_028
    assert "5.273" in out("s06_topk") and "8,952" in out("s06_topk")
    assert "4.673" in out("s07_error_feedback") and "373 pairs of 8 bytes" in TEX and "stops at 5.273" in TEX
    text = out("s08_quantise")
    assert "112,140 bytes sent per rank per step, validation loss 4.319" in text
    assert "sign, rate 1.00:    14,028 bytes sent per rank per step, validation loss 4.850" in text
    assert "rate 1.00:    14,028 bytes sent per rank per step, validation loss nan" in text
    assert "4.898" in text and "all-reduce, rate 0.25:   224,256 bytes sent per rank per step, validation loss 4.744" in text
    assert "to 4.898, against 4.744" in TEX


def test_three_seeds():
    table = rows("s09_ratio")
    assert table["all-reduce"][-2:] == [4.323, 0.004] and table["local SGD, H = 8"][-2:] == [4.333, 0.004]
    diff = 4.333 - 4.323
    assert round(diff, 3) == 0.010 and diff < 2 * math.hypot(0.004, 0.004) and "costs 0.010 over three seeds" in TEX
    assert table["8 bits + feedback"][-2:] == [4.323, 0.004]
    assert round(table["top 1 % + feedback"][-2] - 4.323, 2) == 0.38 and "costs 0.38" in TEX


def test_timings_as_ranges():
    cost = rows("s10_cost")
    allr, topfb, local = cost["all-reduce"], cost["top 1 % + feedback"], cost["local SGD, H = 8"]
    assert "from 7.87\\,ms to 7.38" in TEX and "from 4.95 to 4.47\\,ms" in TEX
    assert allr == [7.87, 4.95] and topfb == [7.38, 4.47]  # the captured run the prose quotes
    assert local[0] < allr[0] * 2 / 3  # more than a third saved
    inj = rows("s11_injected")
    assert inj["all-reduce"] == [7.9, 11.3, 31.3, 234.5] and inj["top 1 %"][2:] == [8.2, 15.9]
    assert all(inj[m][0] >= inj["all-reduce"][0] - 1.0 for m in inj if m != "local SGD, H = 8")
    first = [inj[m][0] for m in inj if m not in ("all-reduce", "local SGD, H = 8")]
    assert (min(first), max(first)) == (6.9, 8.7) and "6.9 to 8.7\\,ms against 7.9" in TEX
    assert abs(7.87 + 224_256 / 1e6 * 1e3 - 234.5) < 5  # compute plus bytes at 1 MB/s
    assert round(224_256 / 1e9 * 1e3, 2) == 0.22 and "takes 0.22\\,ms" in TEX


def test_staleness():
    lines = re.findall(r"^\s+(\S+)\s+(\S+)\s+((?:\S+\s+){7})\s*(\d+)$", out("s12_staleness"), re.M)
    largest = {(float(m), float(r)): int(d) for m, r, _, d in lines}
    assert largest[(0.0, 4.0)] * 4 == largest[(0.0, 2.0)] * 2 == largest[(0.0, 1.0)] * 1 == 4
    assert largest[(0.9, 1.0)] == 0 and largest[(0.9, 0.0625)] == 8
    assert "rate times largest delay is 4" in TEX and "4.829 against 4.840 at rate 2" in TEX
    vals = [float(v) for v in re.findall(r"validation loss (\S+);", out("s13_ps"))]
    assert vals == [5.215, 5.283, 5.289] and "5.215, 5.283 and 5.289" in TEX
    assert round(max(vals) - min(vals), 2) == 0.07 and "a difference of 0.07" in TEX
    stale2 = [int(n) for n in re.findall(r", 2: (\d+)", out("s13_ps"))]
    assert (min(stale2), max(stale2)) == (160, 180) and "160 to 180 of the 300" in TEX
    assert min(vals) < 5.236 < max(vals) and "from 5.215 to 5.289" in TEX


def test_async_and_hogwild():
    text = out("s14_straggler_vs_async")
    assert "300 updates in 2.24 s, validation loss 5.231" in text and "100 updates in 5.23 s, validation loss 5.359" in text
    assert "rate 0.1875: 100 updates in 5.26 s, validation loss 5.207" in text
    assert 2.24 / 5.23 < 0.5 and "5.359 against 5.231" in TEX and "ends at 5.207" in TEX
    times = [float(t) for t in re.findall(r"in\s+(\S+) s", out("s15_hogwild"))]
    losses = [float(v) for v in re.findall(r"loss (0\.\d+) in", out("s15_hogwild"))]
    one, locked, free = times[0], times[1], times[2:]
    assert 1.8 <= one / max(free) and one / min(free) <= 2.5 and 5.5 <= locked / one <= 6.5
    assert locked / max(free) > 10 and max(abs(v - losses[0]) for v in losses[2:]) < 0.0005
    assert "0.29 to 0.34\\,s against 0.66" in TEX and "3.85\\,s" in TEX


def test_dated_box():
    assert round(224_256 / 50e9 * 1e6, 1) == 4.5 and round(224_256 / 125e6 * 1e3, 1) == 1.8
    assert "take 4.5\\,$\\mu$s" in TEX and "they take 1.8\\,ms" in TEX
