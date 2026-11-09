"""What the chapter claims, on two-rank worlds and short runs: this is what CI checks. No test here reads a timing.

Ports 29560-29569, one per test, so that no test waits for a port the previous one has just released.
"""
import ast
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from lab.data import load_sample
from lab.model import TinyGPT
from lab.trainer import split, windows

HERE = Path(__file__).resolve().parents[1]


def load(step, **override):
    """A step's definitions and constants, without its experiment; `override` replaces names in it."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))

    def runs_experiment(node):
        calls = [n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        return isinstance(node, ast.Expr | ast.For) or any(name in ("run", "train") for name in calls)

    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) or not runs_experiment(n)]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


def batch_and_model():
    tok, tokens = load_sample()
    train_data, _ = split(tokens)
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=32, block_size=32)
    starts = torch.randint(len(train_data) - 33, (32,), generator=torch.Generator().manual_seed(2))
    return model, *windows(train_data, starts, 32)


def test_mean_of_means_is_the_gradient_only_for_equal_slices():
    model, x, y = batch_and_model()

    def gradient(x, y):
        model.zero_grad()
        F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    whole = gradient(x, y)
    for slices, equal in (((8, 8, 8, 8), True), ((20, 4, 4, 4), False)):
        parts = [gradient(a, b) for a, b in zip(x.split(slices), y.split(slices), strict=True)]
        plain = torch.stack(parts).mean(0)
        weighted = sum(n / 32 * p for n, p in zip(slices, parts, strict=True))
        assert torch.allclose(weighted, whole, atol=1e-7)
        assert torch.allclose(plain, whole, atol=1e-7) == equal


def test_construction_broadcasts_rank_0_and_the_mutant_does_not():
    step = load("s06_ctor.py")
    results = step["run"](2, 29560)
    assert results[0][0] != results[1][0] and results[0][1] == results[1][1] == results[0][0]

    def no_sync_at_construction(rank, world, port, queue):
        step["start"](rank, world, port)
        torch.manual_seed(rank)
        model = step["DDP"](step["TinyGPT"](step["tok"].vocab_size, d=32, block_size=32), init_sync=False)
        queue.put((rank, step["digest"](model.module)))
        dist.destroy_process_group()

    mutant = step["run"](2, 29561, target=no_sync_at_construction)
    assert mutant[0] != mutant[1]


def test_no_sync_leaves_one_all_reduce_per_optimiser_step():
    totals = load("s09_no_sync.py")["run"](2, 29562)[0]
    assert totals == {False: [1, 2, 3, 4], True: [0, 0, 0, 1]}


def test_an_unused_parameter_crashes_at_the_second_step():
    results = load("s11_unused.py")["run"](2, 29563)
    for done, error in results:
        assert done == 1 and error.startswith("Expected to have finished reduction in the prior iteration")
    fixed = load("s12_find_unused.py")["run"](2, 29564)
    assert all(done == 3 and error is None for done, error in fixed)


def test_uneven_inputs_time_out_and_join_finishes_identical():
    slow = types.SimpleNamespace(sleep=lambda s: time.sleep(min(s, 6)), perf_counter=time.perf_counter)
    results = load("s14_uneven.py", time=slow)["run"](2, 29565)
    assert "finished" in results[0] and "Timed out waiting 5000ms" in results[1]
    quick = types.SimpleNamespace(sleep=lambda s: None, perf_counter=time.perf_counter)
    joined = load("s15_join.py", time=quick)["run"](2, 29566)
    assert all("finished" in line for line in joined)
    assert joined[0].split("weights ")[1] == joined[1].split("weights ")[1]


def test_ddp_stays_close_to_one_process():
    step = load("s05_against_one.py", STEPS=20)
    one = []
    step["train"](step["make_model"](), 1, 0, 20, [], one)
    ddp = torch.from_numpy(step["run"](2, 29567)[0])
    assert max((w - v).abs().max().item() for w, v in zip(ddp, one, strict=True)) < 1e-5


def test_backward_returns_the_mean_and_buckets_follow_the_gradients():
    rows = load("s07_when.py")["run"](2, 29568)
    for from_own, from_mean, _ in rows:
        assert from_own > 1e-3 and from_mean < 1e-7
    assert rows[0][2][0] == "head.bias" and rows[0][2][-1] == "token.weight"
    sizes = load("s08_buckets.py")["run"](2, 29569)[0]
    assert sizes[None] == [37376, "|"] * 3
    assert sizes[0.01] == [37376, "|", 16896, 3072, 17408, "|", 16896, 3072, 17408, "|"]


def test_synced_buffers_are_rank_0s():
    means = load("s10_buffers.py")["run"](2, 29559)
    assert means[0][True] == means[0][False]
    assert means[1][True] != means[0][True] and means[1][False] != means[1][True]
