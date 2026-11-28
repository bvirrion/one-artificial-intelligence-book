"""The exact numbers chapter 22's solutions quote, rerun: bisections, patterns, hashing,
placement, the all-to-all, the rails, and the weekend problem, all on netsim. ex6 is
measured on the laptop and not rerun here; ex2 is worked by hand from s01's functions."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/22-topology-and-collective-cost.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
SOL = re.sub(r"\\omnolink\{([^}]*)\}", r"\1", SOL)
sys.path.insert(0, str(HERE / "steps"))


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1")).stdout
    return " ".join(out.split())


def test_by_hand():
    from s01_recall import ring, tree
    assert round(1e3 * ring(1024, 1e6, 5e-6, 1 / 50e9), 2) == 10.27
    assert round(1e3 * tree(1024, 1e6, 5e-6, 1 / 50e9), 2) == 0.50
    assert "10.27~ms" in SOL and "0.50$~ms, 20 times less" in SOL and "about 28~MB" in SOL


def test_bisection_patterns_hashing():
    ex1 = run("ex1_bisection")
    assert "16 hosts: ring 200 GB/s (25.0 per host of a half), torus 800 GB/s" in ex1
    assert "64 hosts: ring 200 GB/s (6.2 per host" in ex1 and "torus 1600 GB/s (50.0" in ex1
    assert "fat tree 3200 GB/s (100.0 per host of a half)" in ex1
    ex3 = run("ex3_patterns")
    assert "inside racks 0.64 ms" in ex3 and "ring, rack order 0.64 ms" in ex3 and "all-to-all 2.28 ms" in ex3
    ex4 = run("ex4_hashing")
    for row in ("one route mean 38.0% of the ideal, worst 25.0%", "hash mean 62.6% of the ideal, worst 41.1%",
                "two-level rule mean 63.5% of the ideal, worst 50.0%", "all paths mean 100.0%"):
        assert row in ex4, row
    for quoted in ("1,600", "3,200", "0.64~ms", "2.28~ms", "38.0\\,\\%", "62.6\\,\\%", "63.5\\,\\%"):
        assert quoted in SOL, quoted


def test_placement_all_to_all_rails():
    ex5 = run("ex5_placement")
    assert "4 whole racks 19.38 ms 4 per rack, rack order 19.38 ms 4 per rack, dealt round 38.75 ms" in ex5
    ex7 = run("ex7_all_to_all")
    assert "4 x 4 x 4 torus bisection 3.2 TB/s, all-to-all 0.33 ms, ring all-reduce 19.69 ms" in ex7
    assert "fat tree 1:1 bisection 19.2 TB/s, all-to-all 0.11 ms, ring all-reduce 3.28 ms" in ex7
    ex8 = run("ex8_rails")
    assert "non-blocking flat ring 39.38 ms, hierarchy 8.26 ms" in ex8
    assert "rails, 4:1 spine flat ring 157.50 ms, hierarchy 8.26 ms" in ex8
    for quoted in ("19.38~ms", "38.75~ms", "19.2~TB/s", "0.11~ms", "0.33", "3.28~ms", "157.50"):
        assert quoted in SOL, quoted


def test_weekend_problem():
    pb = run("pb_budget")
    assert "flat ring 560.36 ms tree 2986.75 ms hierarchy 122.64 ms best: hierarchy" in pb
    assert "4,096 bytes: flat ring 2550 us, tree 81 us, hierarchy 380 us" in pb
    assert "1,048,576 bytes: flat ring 2592 us, tree 304 us, hierarchy 389 us" in pb
    assert "the hierarchy beats the tree from 1,466 kB; the flat ring beats the tree from 14.2 MB" in pb
    for quoted in ("560.36~ms", "2,986.75~ms", "122.64~ms", "2,550, 81 and 380", "2,592, 304 and 389",
                   "1,466~kB", "14.2~MB", "4.6 times", "24 times"):
        assert quoted in SOL, quoted
