"""Every numerical answer in the solutions file, recomputed."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/deep-learning/solutions/05-inside-autograd.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script, *args, env=None):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script), *args], capture_output=True, text=True,
                          check=True, env=env).stdout


def test_exercise_1():
    out = run("leaf_table.py")
    assert "a.clone()                          leaf False requires_grad True" in out
    assert "a.detach()                         leaf True  requires_grad False" in out


def test_exercise_2():
    assert [int(x) for x in re.findall(r" (\d+)$", run("versions.py"), re.M)] == [0, 1, 2, 2, 3, 3]


def test_exercise_4():
    out = run("clip_compare.py")
    assert "0.9887" in out and "cosine 1.0" in out and "[0.6, -0.8, 0.02]" in out


def test_exercise_5():
    out = run("trainable_audit.py")
    assert "detach in the middle: ['a.weight', 'a.bias']" in out
    assert "all units dead: ['a.weight', 'a.bias', 'b.weight']" in out


def test_exercise_6():
    out = run("saved_bytes.py")
    assert "total 163332 bytes" in out
    assert 65536 + 2560 + 4 == 68100


def test_exercise_6_which_tensors_repeat():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
    x, y = torch.randn(64, 64), torch.randint(0, 10, (64,))
    seen = []

    def pack(t):
        seen.append((tuple(t.shape), t.data_ptr()))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        nn.functional.cross_entropy(net(x), y)
    ptrs = {s: [p for sh, p in seen if sh == s] for s, _ in seen}
    assert ptrs[(64, 256)][0] == ptrs[(64, 256)][1] and ptrs[(64, 10)][0] == ptrs[(64, 10)][1]
    assert seen[0][1] == x.data_ptr() and (256, 64) not in ptrs and (64, 256) in ptrs
    assert net[0].weight.data_ptr() not in [p for _, p in seen]


def test_exercise_7():
    out = run("ste_quantise.py")
    assert "plain round: loss 14.215" in out and "straight-through: loss 0.000, weights [3.0, -2.0, 1.0, -0.0]" in out


@pytest.mark.reference
def test_exercise_8():
    out = run("power_hvp.py")
    assert "product 21: estimate 1.86128" in out and "largest eigenvalue 1.86128" in out


def test_problem_arithmetic():
    assert 4 * 68096 + 4 == 272388 and 4 * 65536 + 2560 + 4 == 264708 and 3 * 65536 + 2560 + 4 == 199172
    for b, w, k, kept in ((64, 256, 1, 68100), (256, 256, 1, 272388), (64, 1024, 1, 264708), (64, 256, 3, 199172)):
        assert 4 * b * (k * w + 10) + 4 == kept
    assert round(16e9 / 122e3 / 1000) == 131
    assert round(16e9 / 122e3 / 20 / 3600, 1) == 1.8
    assert round(47000 / 2560) == 18 and round(60000 / 2560) == 23 and 3000 * 64 * 10 * 4 == 7_680_000
    assert math.isclose(27.34 / 2.0, 13.67, abs_tol=0.01)


@pytest.mark.reference
def test_problem_runs():
    rows = re.findall(r"kept\s+(\d+)\s+measured\s+(\d+) bytes/step\s+per parameter\s+([\d.]+)\s+ratio ([\d.]+)",
                      run("leak_budget.py"))
    assert [int(r[0]) for r in rows] == [68100, 272388, 18948, 264708, 199172]
    assert all(1.2 < float(r[3]) < 2.3 for r in rows)
    out = run("leak_candidates.py")
    got = dict((n.strip(), int(v)) for n, v in re.findall(r"^(.{24}) +(\d+) bytes/step", out, re.M))
    assert all(70_000 < got[k] < 170_000 for k in ("total += loss", "keep the logits", "hook keeps the output"))
    assert got["total += loss.item()"] < 6000 and got["keep a preallocated copy"] < 6000
    assert 30_000 < got["keep logits.detach()"] < 90_000
    env = {**os.environ, "MALLOC_MMAP_THRESHOLD_": "4096"}
    assert int(re.search(r" (\d+) bytes", run("leak_candidates.py", "keep logits.detach()", env=env))[1]) < 9000
    phases = [float(v) for v in re.findall(r"([\d.]+) bytes/step", run("warmup_drift.py"))]
    assert phases[0] > 1000 and all(v < 100 for v in phases[1:])
