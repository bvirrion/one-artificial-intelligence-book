"""The numbers chapter 18's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here. s07's times are measured and
checked by their order only."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/18-scheduling-and-memory-allocation.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_orders():
    assert "17 tensors, 2624 KiB written; peak live 576 KiB" in out("s01")
    assert "2,624~KiB written, never more than 576~KiB" in TEX
    s02 = out("s02")
    assert "as traced: valid True, peak 1280 KiB" in s02 and "branch by branch: valid True, peak 640 KiB" in s02
    assert "1,280~KiB" in TEX and "640~KiB, exactly half" in TEX
    s03 = out("s03")
    assert "is the best: 60 of 200" in s03 and "greedy order is the best : 114 of 200" in s03
    assert "worst greedy/best 1.50" in s03 and "in 114, and at worst it needs one and a half" in TEX


def test_remat():
    s04 = out("s04")
    for label, peak, share in (("keep everything", "5.31", "0.0"), ("segments of 1 blocks", "1.56", "16.7"),
                               ("segments of 2 blocks", "1.38", "25.0"),
                               ("segments of 16 blocks", "5.31", "32.3")):
        assert re.search(rf"{label} peak {peak} MiB, recomputed [\d.]+ GFLOP \(\+ ?{share} %", s04), label
    s05 = out("s05")
    assert "keep everything peak 5.31 MiB at du16" in s05
    assert "checkpoint block 16 peak 5.31 MiB at du16 products recomputed: 1" in s05
    assert "checkpoint block 1 peak 5.06 MiB" in s05
    assert "256 1285S 100S 12.8 32.3%" in out("s06") and "100$S$ against 1,285$S$" in TEX
    s08 = out("s08")
    assert "preserve_rng_state=True: largest gradient difference 0.00e+00, equal True" in s08
    assert "preserve_rng_state=False: largest gradient difference 1.04e-02, equal False" in s08


def test_selective_and_planning():
    s09 = out("s09")
    assert "T = 1024: the block keeps 800 MiB" in s09
    assert "budget 50%: keep 160 MiB, recompute 8.94 GFLOP (12.9 % of a forward)" in s09
    assert "budget 10%: keep 32 MiB, recompute 43.32 GFLOP (62.7 % of a forward)" in s09
    assert "budget 50%: keep 20 MiB, recompute 0.15 GFLOP ( 2.2 % of a forward)" in s09
    s10 = out("s10")
    assert "first fit, largest first : arena 1280 KiB" in s10 and "arena 704 KiB" in s10
    assert "in birth order: arena 1344 KiB" in s10 and "in birth order: arena 768 KiB" in s10
    s11 = out("s11")
    assert "jaxpr: 44 equations; sum of sizes 9792 KiB, peak live 832 KiB, first-fit arena 896 KiB" in s11
    assert "XLA: 16 operations after fusion; temporaries 320 KiB in one allocation" in s11
    assert "multiply_multiply_fusion.3 256 KiB at offset 0 KiB" in s11


def test_arena_figure_matches_first_fit():
    """The schematic's rectangles are s10's offsets, largest first, branch by branch."""
    sys.path.insert(0, str(HERE / "steps"))
    import torch
    from liveness import last_uses
    from s01_lifetimes import traced_graph
    from s02_two_orders import Branches, branch_first
    from s10_arena import first_fit
    graph, keep = traced_graph(Branches(), torch.randn(64, 256))
    order = branch_first(graph)
    offsets, size = first_fit(graph, order, keep)
    last = last_uses(graph, order, keep)
    drawn = re.search(r"\\foreach \\n/\\b/\\l/\\o/\\s/\\c in \{(.*?)\} \{", TEX).group(1)
    for item in drawn.split(", "):
        name, b, end, o, s, _ = item.replace("\\_", "_").split("/")
        assert order.index(name) == int(b) and offsets[name] == int(o) * 1024, name
        assert min(last[name], len(order) - 1) == int(end) and graph[name].nbytes == int(s) * 1024
    assert size == 704 * 1024


def test_allocator():
    s12 = out("s12")
    assert "step 200: T 1562; 2400 requests, 13 reservations; most in use 143.86 MiB, reserved 168.00 MiB" in s12
    s13 = out("s13")
    assert "in use 40 MiB, reserved 80 MiB, 4 segments" in s13
    assert "Tried to allocate 12.00 MiB; capacity 80.00 MiB, 40.00 MiB in use," in s13
    assert "40.00 MiB reserved but free, the largest free block 5.00 MiB" in s13


def test_torch_checkpoint():
    s07 = out("s07")
    peaks = dict(re.findall(r"(keep everything|every block|segments of 4|the last block only) +peak +([\d.]+) MiB", s07))
    assert peaks == {"keep everything": "73.00", "every block": "35.58", "segments of 4": "43.06",
                     "the last block only": "73.01"}
    times = dict(re.findall(r"(\w[\w ]*?) +peak .*?\(([\d.]+)x\)", s07))
    assert times["the last block only"] < times["every block"] < times["segments of 4"]
    for quoted in ("73.00~MiB", "35.58~MiB", "43.06~MiB", "73.01~MiB", f"{times['every block']} times",
                   f"{times['segments of 4']} times", f"is {times['the last block only']} times"):
        assert quoted in TEX, quoted
