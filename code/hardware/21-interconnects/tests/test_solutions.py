"""The exact numbers chapter 21's solutions quote, rerun: the traffic patterns, duplex,
the access link, the receiver's ports, the ring and the fairness check, and the weekend
problem, all on netsim. ex4 is measured on the laptop and not rerun here; ex2 is worked
by hand from s02's output."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/21-interconnects.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
SOL = re.sub(r"\\omnolink\{([^}]*)\}", r"\1", SOL)


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1")).stdout
    return " ".join(out.split())


def test_patterns_and_links():
    ex1 = run("ex1_ring_or_incast")
    assert "ring 4 flows, done in 20.00 ms; busiest link carries 1 GB" in ex1
    assert "incast to h0 3 flows, done in 60.00 ms; busiest link carries 3 GB" in ex1
    assert "all pairs 12 flows, done in 60.00 ms" in ex1
    ex3 = run("ex3_duplex")
    assert "full duplex: 20.00 ms one channel: 40.00 ms" in ex3
    ex5 = run("ex5_access")
    assert "max-min: slow 100 Gb/s, x 150 Gb/s, y 150 Gb/s" in ex5
    assert "x 53.33 ms, y 53.33 ms, slow 80.00 ms" in ex5
    ex6 = run("ex6_two_ports")
    assert "(s09) 0.40 s two receivers 0.20 s one receiver, two ports 0.20 s" in ex6
    for quoted in ("20~ms", "60~ms", "53.3~ms", "80~ms", "0.40~s", "0.20~s"):
        assert quoted in SOL, quoted


def test_ring_and_fairness():
    ex7 = run("ex7_ring")
    assert "8 GPUs: netsim 3.89 ms, slowest flow 450 GB/s" in ex7
    assert "16 GPUs: netsim 37.50 ms, slowest flow 50 GB/s; formula with NVLink 4.17 ms, with the NIC 37.50" in ex7
    ex8 = run("ex8_check_fairness")
    assert "max-min within capacity 1000 of 1000, every flow bottlenecked 1000 of 1000" in ex8
    assert "equal split within capacity 1000 of 1000, every flow bottlenecked 535 of 1000" in ex8
    for quoted in ("3.89~ms", "37.5~ms", "4.17~ms", "535"):
        assert quoted in SOL, quoted


def test_weekend_problem():
    pb = run("pb_slowest_link")
    assert "200.0 ms: gpu0A -> pcie0A -> nic0A -> leaf" in pb and "slowest nic0A -> leaf, 50 GB/s" in pb
    assert "22.2 ms: gpu0A -> nvswitchA -> gpu1A" in pb and "9 times faster" in pb
    assert "156.2 ms" in pb and "slowest gpu0A -> pcie0A, 64 GB/s; 1.28 times faster" in pb
    assert "one NIC per GPU 200.0 ms, 400 GB/s in all two NICs per server 800.0 ms, 100 GB/s in all" in pb
    for quoted in ("200~ms", "22.2~ms", "156~ms", "1.28", "800~ms"):
        assert quoted in SOL, quoted
