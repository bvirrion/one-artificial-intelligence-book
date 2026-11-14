"""Every numerical answer in the solutions file, recomputed. Scripts that train models or read
BASE are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from lab.transcoder import Graph, influence

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/07-transcoders-and-attribution-graphs.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
OUT = HERE / "outputs"


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                         text=True, check=True)
    return out.stdout


def test_the_direct_and_indirect_effects():
    prune = (OUT / "s08_prune.txt").read_text()
    assert "answer       <- f0.64@7 +1.97, f0.127@7 +1.80, f1.113@7 +1.11" in prune
    assert "f1.113@7     <- f0.127@7 +0.18" in prune and "f1.79@7      <- f0.64@7 +0.12, f0.127@7 +0.07" in prune
    assert "(graph predicts -2.75)" in (OUT / "s11_intervene.txt").read_text()
    assert round(-2.75 + 1.80, 2) == -0.95 and "add about $-0.95$ to the direct $-1.80$" in SOL
    assert round(8.2550 - 1.80, 3) == 6.455 and "$8.2550 - 1.80 = 6.455$" in SOL
    assert "The measured effect, about one nat ($8.26$ to $7.19$)" in SOL


def test_the_three_node_influence():
    nodes = [("embed", -1, 0, 0), ("feature", 0, 0, 0), ("logit", 1, 0, 0)]
    A = torch.tensor([[0.0, 0, 0], [2.0, 0, 0], [1.0, 3.0, 0]])
    inf = influence(Graph(nodes, torch.ones(3), A, A, torch.zeros(3), 2, [0]))
    assert inf[1].item() == pytest.approx(0.75) and inf[0].item() == pytest.approx(1.0)
    assert "$W_{ae} = 0.25$ and $W_{af} = 0.75$" in SOL


def test_the_node_counts():
    graph = (OUT / "s06_graph.txt").read_text()
    assert "{'embed': 8, 'feature': 128, 'error': 16, 'logit': 1}" in graph
    assert 2 * 8 * 8 == 128 and 8 + 128 + 16 + 1 == 153 and 128 + 1 == 129
    assert "129 backward passes" in SOL
    base = 4 * 16 * 16
    assert base == 1024 and 4 * 16 == 64 and base + 64 + 16 + 1 == 1105
    assert "1\\,105 nodes and 1\\,025 backward passes" in SOL
    assert "691 nodes, 49 features kept" in (OUT / "s13_base.txt").read_text()
    assert 10 + 4 * 16 * 10 + 4 * 10 + 1 == 691 and "= 691$ nodes" in SOL


def test_the_pruning_thresholds():
    out = run("keep.py")
    for line in ("keep 0.50: features kept, from 2 to 3, median 2",
                 "keep 0.80: features kept, from 5 to 9, median 6",
                 "keep 0.95: features kept, from 14 to 26, median 20",
                 "keep 0.99: features kept, from 36 to 46, median 42"):
        assert line in out
    assert "for 0.99, 36 to 46 (median 42), out of 128" in SOL
    assert round(1 - 0.81, 2) == 0.19 and "here 0.19 of the features' influence" in SOL


def test_seen_and_held_out_graphs():
    out = run("seen_held.py")
    assert "seen                  0.456                         0.784         0.020" in out
    assert "held out              0.398                         0.695         0.070" in out
    assert "the error share, 0.020 and 0.070" in SOL


def test_moving_the_embedding():
    out = run("embedding.py")
    for line in ("alpha 0.00: Tetel  0.87", "alpha 0.25: Tetel  0.59",
                 "alpha 0.50: Divas  0.31   P(Tetel) 0.11", "alpha 0.75: Pebi   0.36",
                 "alpha 1.00: Pebi   0.77", "alpha 1.50: Pebi   0.94"):
        assert line in out
    assert "then Divas at 0.31 (Tetel 0.11), then Pebi, the river of Rosas, at 0.36, 0.77 and 0.94" in SOL


@pytest.mark.reference
def test_transcoder_sizes():
    out = run("sizes.py")
    for line in ("  32       0.0109        0.0080    0.000    0.000            30 of 30",
                 "  64       0.0082        0.0048    0.016    0.094            30 of 30",
                 " 128       0.0065        0.0040    0.195    0.195            30 of 30",
                 " 256       0.0060        0.0037    0.336    0.398            30 of 30"):
        assert line in out
    assert "0.336 and 0.398" in SOL


@pytest.mark.reference
def test_ten_times_longer():
    out = run("long.py")
    assert "1000  0.817  1.00   1.00          1.00              0.97" in out
    assert "7999  0.612  1.00   1.00          1.00              0.73" in out
    held = [float(line.split()[-1]) for line in out.splitlines()[1:11]
            if line.split()[0].isdigit() and int(line.split()[0]) >= 2000]
    assert min(held) == 0.70 and max(held) == 0.83
    assert "800 steps: Tetun -> Tetel; error share 0.116" in out
    assert "8000 steps: Tetun -> Tetel; error share 0.170" in out
    assert "error 0        at 'is'     0.103" in out and "embed          at 'Tetun'  0.363" in out
    assert "between 0.70 and 0.83 from step 2\\,000 on, and end at 0.73" in SOL
    assert round(90 / 140, 2) == 0.64 and "a ratio of 0.64" in SOL


@pytest.mark.reference
def test_tracing_twenty_graphs():
    out = run("tracing.py").split("BASE\n")
    parsed = []
    for part in out:
        rows = [line.split() for line in part.splitlines() if line.strip()[:1].isdigit()]
        parsed.append([(int(r[0]), float(r[1]), r[2], float(r[3]), float(r[4])) for r in rows])
    world, base = parsed
    assert len(world) == len(base) == 10

    def median(v):
        v = sorted(v)
        return (v[4] + v[5]) / 2

    assert [r[0] for r in world] == [6, 6, 9, 7, 6, 5, 9, 6, 8, 7]
    assert median([r[0] for r in world]) == 6.5 and median([r[0] for r in base]) == 53
    assert round(median([r[1] for r in world]), 3) == 0.075
    assert round(median([r[1] for r in base]), 3) == 0.098
    assert (min(r[1] for r in world), max(r[1] for r in world)) == (0.043, 0.166)
    assert (min(r[1] for r in base), max(r[1] for r in base)) == (0.077, 0.159)
    assert sum(r[2] == "f0.64@7" for r in world) == 7 and world[0][2] == "f0.127@7"
    assert all(r[2].startswith("f0.") and r[2].endswith("@15") for r in base)

    def agree(rows):
        sign = sum(r[3] * r[4] > 0 for r in rows)
        two = sum(r[3] * r[4] > 0 and 0.5 <= r[4] / r[3] <= 2 for r in rows)
        return sign, two

    assert agree(world) == (10, 6) and agree(base) == (7, 0)
    ratios = sorted(r[4] / r[3] for r in world)
    assert round(ratios[0], 2) == 0.32 and round(ratios[-1], 2) == 0.87
    assert max(r[4] / r[3] for r in base) < 0.5
    assert sorted(r[3] for r in base if r[4] > 0) == [-4.45, -1.49, -0.73]
    assert "world model 10 of 10 in sign and 6 of 10 within a factor of two" in SOL
    assert "BASE 7 of 10 in sign and none within a factor of two" in SOL
    assert "median 0.075 (0.043 to 0.166), BASE median 0.098 (0.077 to 0.159)" in SOL
