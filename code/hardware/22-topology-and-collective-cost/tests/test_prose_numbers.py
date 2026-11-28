"""The numbers chapter 22's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here. s02 is measured and checked by
what the prose says of it."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/22-topology-and-collective-cost.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
TEX = re.sub(r"\\omnolink\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_recall_topologies_fat_tree():
    s01 = out("s01")
    assert "1024 4 kB 10.230 0.051 0.102" in s01 and "1024 1 GB 50.191 200.050 400.100" in s01
    assert "10.23~ms by the ring and 0.10 by the tree" in TEX and "50.19~ms by the ring and 400" in TEX
    s03 = out("s03")
    assert "star 1 16 2 800" in s03 and "ring 16 32 10 200" in s03 and "fat tree k=4 20 48 6 800" in s03
    s04 = out("s04")
    assert "one route per pair 40.0 ms, 25% of full rate" in s04 and "two-level rule 10.0 ms, 100%" in s04
    s05 = out("s05")
    assert "bisection 200 GB/s" in s05 and "across pods: 40.0 ms" in s05 and "edge switch: 10.0 ms" in s05
    assert "takes 40~ms instead of 10" in TEX and "from 800 to 200~GB/s" in TEX


def test_ring_model_crossover():
    s06 = out("s06")
    assert "8 spines, 1:1 19.69 59.06 19.69" in s06 and "2 spines, 4:1 19.69 98.44 78.75" in s06
    for quoted in ("19.69~ms", "59.06~ms", "98.44", "78.75"):
        assert quoted in TEX, quoted
    s07 = out("s07")
    assert "one switch 268,435,456 5.915 5.915 32.272 32.272" in s07
    assert "4:1, random 268,435,456 5.915 27.054 32.272 72.538" in s07
    assert "27.05~ms against the 5.92 predicted, and the tree 72.54 against 32.27" in TEX
    s08 = out("s08")
    assert "ring 630 us, tree 60 us; the ring is 10.4 times slower" in s08
    assert "5.68 MB in netsim, 5.68 MB by the formula" in s08 and "5.68~MB here" in TEX


def test_hierarchy_torus():
    s09 = out("s09")
    assert "flat ring of 64: 39.38 ms" in s09 and "via leaders: 48.33 ms" in s09
    assert "via every GPU: 8.26 ms (3.89 inside, 4.38 across)" in s09
    for quoted in ("39.38~ms", "48.33~ms", "8.26~ms", "3.89~ms", "4.38 across"):
        assert quoted in TEX, quoted
    s10 = out("s10")
    assert "4,096 0.630 0.090 0.090" in s10 and "1,073,741,824 21.769 21.229 10.660" in s10
    assert "21.77 and 21.23~ms" in TEX and "10.66~ms" in TEX


def test_measured_validation():
    s02 = out("s02")
    pp = re.search(r"ping-pong: alpha ([\d.]+) us, 1/beta ([\d.]+) GB/s", s02)
    own = re.search(r"own times: alpha ([\d.]+) us, 1/beta ([\d.]+) GB/s", s02)
    assert f"$\\alpha = {pp[1]}$~microseconds and {pp[2]}~GB/s" in TEX
    assert f"$\\alpha$ is {own[1]}~microseconds and the bandwidth {own[2]}~GB/s" in TEX
    rows = re.findall(r"([\d,]+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", s02.split("own times")[1])
    for _, ring, model, _, _ in rows:
        assert abs(float(model) / float(ring) - 1) < 0.05, "the ring-fitted model within 5 %"
    assert "1.86 measured for the ring at 4~kB" in TEX and "74.42~ms against 32.89" in TEX
