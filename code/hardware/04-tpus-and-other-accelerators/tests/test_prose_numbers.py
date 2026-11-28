"""Each number chapter 4's prose quotes from a run: the phrase is in the text and the printed number agrees.
Every output is counted, exact or arithmetic on published figures, so the checks are exact."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/04-tpus-and-other-accelerators.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


def test_array_counts():
    small, large = out("s02_systolic")
    assert "10 beats" in small and "utilisation 0.40" in small and "406 beats" in large and "0.99" in large
    assert "10 beats for 64 multiply-adds" in TEX and "Four hundred rows take 406 beats, 99\\,\\%" in TEX
    wave = out("s03_wavefront")
    assert len(wave) == 10 and max(int(w.split()[-4]) for w in wave) == 12 and "12 cells at its widest" in TEX
    assert "4.4e-16" in out("s04_equal")[0]


def test_utilisation_padding_bandwidth():
    util = out("s05_utilisation")
    assert "255 beats, utilisation 0.004" in util[0] and "utilisation 0.502" in util[3] and "0.942" in util[5]
    assert "0.4\\,\\% busy" in TEX and "half of it at $M = 256$" in TEX and "94\\,\\% at $4\\,096$" in TEX
    pad = out("s06_padding")
    assert "49.6% padding" in pad[2] and "33.1% padding" in pad[6] and "49.6\\,\\% of the busy" in TEX
    bw = out("s07_bandwidth")
    assert "48.6 bytes a beat" in bw[0] and "1,349 beats" in bw[0] and "14.8%" in bw[4]
    assert "takes 1\\,349 beats to arrive" in TEX and "at most 14.8\\,\\%" in TEX
    db = out("s08_double_buffer")
    assert "saved  15%" in db[0] and "saved  38%" in db[1] and "saved  25%" in db[2]
    assert "saves 15\\,\\%" in TEX and "saves 38\\,\\%" in TEX and "falls to 25\\,\\%" in TEX


def test_int_and_published():
    assert all("int32 array exact: True" in line for line in out("s09_int8")[:3])
    crash = out("s10_int16")
    assert crash[-1] == "OverflowError: partial sum 41242 overflows int16 at cell (9, 0), beat 9"
    assert "stops at beat 9, in cell $(9, 0)$, where a sum has reached 41\\,242" in TEX
    assert 41242 - 65536 == -24294 and "becomes $-24\\,294$" in TEX
    tc = out("s11_tensor_core_shapes")
    assert "2,048 multiply-adds, 8 tensor-core clocks" in tc[0] and "128 mma instructions" in tc[1]
    assert "256 clocks" in tc[2] and "16 beats" in tc[3]
    table = out("s12_compare")
    assert table[1].split()[-1] == "2,706" and table[3].split()[-1] == "201" and "2\\,706 operations" in TEX
