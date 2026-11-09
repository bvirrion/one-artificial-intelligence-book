"""What the chapter claims, on short runs and fixed inputs: this is what CI checks. No test here reads a timing."""
import ast
import math
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import all_reduce_mean, connect, global_batch
from lab.model import TinyGPT
from lab.trainer import split

HERE = Path(__file__).resolve().parents[1]


def functions(step, *names):
    """Only the named functions of a step file, without running its experiment."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    space = {"torch": torch, "all_reduce_mean": all_reduce_mean}
    exec(compile(tree, step, "exec"), space)
    return [space[n] for n in names]


amdahl, fit_serial = functions("s05_amdahl.py", "amdahl", "fit_serial")
sys.path.insert(0, str(HERE / "steps"))
model = __import__("s12_project")  # prints its table on import; it is a model, so it is cheap


def test_amdahl_fit_recovers_a_planted_serial_fraction():
    s, p = 0.3, 2.7
    for world in (2, 3, 4, 16):
        speedup = (s + p) / (s + p / world)
        assert fit_serial(speedup, world) == pytest.approx(s / (s + p), rel=1e-12)
        assert amdahl(s / (s + p), world) == pytest.approx(speedup, rel=1e-12)


def efficiency_ok(efficiency):
    """Speedup 2.4 on 4 workers is efficiency 0.6; ideal speedup is efficiency 1."""
    return math.isclose(efficiency(2.4, 4), 0.6) and math.isclose(efficiency(4.0, 4), 1.0)


def test_efficiency_and_its_mutant():
    assert efficiency_ok(lambda speedup, world: speedup / world)
    assert not efficiency_ok(lambda speedup, world: speedup / (world + 1))


def test_model_without_exchange_is_amdahl():
    one = model.S + model.P1
    for world in (1, 2, 4, 64, 1024):
        no_exchange = one / (model.S + model.P1 / world)
        assert no_exchange == pytest.approx(amdahl(model.S / one, world), rel=1e-12)


def test_model_shapes():
    one = model.S + model.P1
    constant, logp, linear = model.COMM.values()
    assert all(c(1) == 0 for c in model.COMM.values())
    assert one / model.step_time(1024, constant) < one / (model.S + model.C)  # below the ceiling
    best_linear = min(range(1, 1025), key=lambda w: model.step_time(w, linear))
    assert best_linear == round(math.sqrt(model.P1 / model.C))
    best_log = min(range(1, 1025), key=lambda w: model.step_time(w, logp))
    assert abs(best_log - model.P1 * math.log(2) / model.C) < 1


def _train(rank, world, steps, port, out):
    tok, tokens = load_sample()
    data = split(tokens)[0]
    torch.manual_seed(1)
    net = TinyGPT(tok.vocab_size, d=16, block_size=16)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    group = connect(rank, world, port, timeout=30)
    for _ in range(steps):
        x, y = global_batch(data, g, world, 8 // world, 16, rank)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, net.parameters())
        opt.step()
    if rank == 0:
        out.put(torch.cat([p.detach().reshape(-1) for p in net.parameters()]).tolist())


def _world(world, port):
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    procs = [ctx.Process(target=_train, args=(r, world, 5, port, out)) for r in range(world)]
    for p in procs:
        p.start()
    weights = out.get(timeout=60)
    for p in procs:
        p.join(timeout=30)
    return weights


def test_splitting_the_batch_trains_the_same_model():
    """Strong scaling as the chapter does it: the same global batch, so the same model up to rounding."""
    one, two = _world(1, 29528), _world(2, 29529)
    assert torch.allclose(torch.tensor(one), torch.tensor(two), atol=1e-5)


def test_jitter_efficiency_falls_with_world():
    out = subprocess.run([sys.executable, str(HERE / "exercises" / "jitter.py")], capture_output=True, text=True,
                         timeout=60, check=True).stdout
    rows = [line.split() for line in out.splitlines()[1:]]
    eff = [float(r[3]) for r in rows]
    assert all(a >= b - 0.01 for a, b in zip(eff, eff[1:], strict=False))
    assert 0.83 < eff[-1] < 0.89
