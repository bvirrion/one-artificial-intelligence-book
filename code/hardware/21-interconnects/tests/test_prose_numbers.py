"""The numbers chapter 21's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here. s01 to s05 are measured and
checked by their order and by what the prose says of them."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/21-interconnects.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
TEX = re.sub(r"\\omnolink\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_rdma_model_and_basics():
    s06 = out("s06")
    assert "alpha 0.6 us, beta 20 ps per byte (50 GB/s); half the time is alpha at 30 kB" in s06
    assert "0.6~microseconds and 50~GB/s, so that its two terms are equal at 30~kB" in TEX
    assert out("s07").count("True") == 4


def test_sharing_sum_incast_paths():
    s08 = out("s08")
    assert "first 50 Gb/s, second 50 Gb/s; done at 0.16 s" in s08 and "both end at 0.16~s" in TEX
    assert "a->b 50 Gb/s, a->c 50 Gb/s, b->c 150 Gb/s" in s08 and "b->c 0.053 s" in s08
    assert "0.053~s" in TEX
    s09 = out("s09")
    assert "planned, NIC bandwidths added: 0.20 s" in s09 and "netsim: 0.40 s" in s09
    assert "expects 0.20~s" in TEX and "take 0.40" in TEX
    s10 = out("s10")
    assert "16 20.48 1.39 960 19.20" in s10 and "the 4 kB message alone: 0.08 us" in s10
    for quoted in ("20.48~ms", "1.39~microseconds", "960~MB", "19.2~ms", "against 0.08 alone"):
        assert quoted in TEX, quoted
    s11 = out("s11")
    assert "gpu0A to gpu1A: 2.22 ms" in s11 and "gpu0A to gpu0B: 20.00 ms" in s11
    assert "2.22 ms, 9 times too fast" in s11 and "2.22~ms on NVLink" in TEX and "9 times too fast" in TEX


def test_measured_quotes_and_order():
    s02, s04 = out("s02"), out("s04")
    tcp = re.search(r"alpha ([\d.]+) us, 1/beta ([\d.]+) GB/s; alpha and n beta are equal at ([\d,]+) kB", s02)
    shm = re.search(r"alpha ([\d.]+) us, 1/beta ([\d.]+) GB/s", s04)
    assert float(shm[1]) * 10 < float(tcp[1]), "shared memory's alpha is many times smaller"
    assert f"\\alpha = {tcp[1]}$~microseconds and $1/\\beta = {tcp[2]}$~GB/s" in TEX
    assert f"equal at {tcp[3]}~kB" in TEX and f"\\alpha = {shm[1]}$~microseconds" in TEX
    assert f"{round(float(tcp[1]) / float(shm[1]))} times" in TEX
    s03 = out("s03")
    small, large, ratio = re.search(r"64-byte messages: ([\d.]+) MB/s 8 MiB messages: ([\d.]+) MB/s "
                                    r"the small-message figure is ([\d,]+) times", s03).groups()
    assert f"give {small}~MB/s" in TEX and f"{ratio} times apart" in TEX
    s05 = out("s05")
    assert "2,097,152 102.03 207.89 203.21 9.0" in s05 and "8,388,608 447.62 848.46 1152.37 23.0" in s05
    assert "take 102~microseconds" in TEX and "takes 1,152~microseconds against shared memory's 848" in TEX
    s01 = out("s01")
    assert "2,097,152 214.85 9.76" in s01 and "8,388,608 1169.09 7.18" in s01 and "9.76~GB/s" in TEX
