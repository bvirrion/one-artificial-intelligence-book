"""What the chapter claims, on small worlds and seeded inputs: this is what CI checks. No test here reads a timing.

Ports: 29540-29543 for lab.collectives, 29544-29547 for the steps' own meshes, 29548 for the swap. At most four processes at once.
"""
import ast
import math
import multiprocessing as mp
import time
from pathlib import Path

import pytest
import torch
from lab.collectives import all_gather, all_reduce, broadcast, connect_mesh, exchange, reduce_scatter

HERE = Path(__file__).resolve().parents[1]
LAB_PORT, STEP_PORT, SWAP_PORT = 29540, 29544, 29548
N = 1_001  # not a multiple of 2, 3 or 4: the chunks of a ring are uneven


def load(step):
    """A step's definitions, without its experiment: top-level expressions and loops are dropped."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if not isinstance(n, ast.Expr | ast.For)]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    return space


def in_world(world, fn, port=LAB_PORT):
    """Run fn(group) on every rank of a fresh mesh; the results in rank order."""
    ctx = mp.get_context("fork")
    queue = ctx.Queue()

    def worker(rank):
        group = connect_mesh(rank, world, port, timeout=30)
        try:
            queue.put((rank, fn(group)))
        except Exception as e:  # reported, then the sockets stay open while the others notice
            queue.put((rank, f"{type(e).__name__}: {e}"))
            time.sleep(1)

    workers = [ctx.Process(target=worker, args=(r,)) for r in range(world)]
    for p in workers:
        p.start()
    results = dict(queue.get(timeout=60) for _ in workers)
    for p in workers:
        p.join(timeout=30)
    return [results[r] for r in range(world)]


def seeded(world):
    return [torch.randn(N, generator=torch.Generator().manual_seed(r)) for r in range(world)]


def every_collective(group):
    inputs, world, rank = seeded(group.world), group.world, group.rank
    total = sum(inputs[1:], inputs[0].clone())
    root = 1 % world
    checks, sums = {}, {}
    for algo in ("tree", "star"):
        out = broadcast(group, inputs[rank], root=root, algo=algo)
        checks[f"broadcast {algo}"] = torch.equal(out, inputs[root])
    out = all_gather(group, inputs[rank])
    checks["all-gather"] = torch.equal(out, torch.cat(inputs))
    out = reduce_scatter(group, inputs[rank])
    checks["reduce-scatter"] = torch.allclose(out, torch.tensor_split(total, world)[rank], atol=1e-5)
    for algo in ("star", "doubling", "ring"):
        out = all_reduce(group, inputs[rank], op="sum", algo=algo)
        checks[f"all-reduce {algo}"] = torch.allclose(out, total, atol=1e-5)
        sums[algo] = out.numpy().tobytes()
        mean = all_reduce(group, inputs[rank], op="mean", algo=algo)
        checks[f"mean {algo}"] = torch.allclose(mean, total / world, atol=1e-6)
    return checks, sums


@pytest.mark.parametrize("world", [2, 3, 4])
def test_every_collective_equals_the_local_computation(world):
    results = in_world(world, every_collective)
    assert all(not isinstance(r, str) for r in results), results
    for checks, _ in results:
        assert all(checks.values()), checks
    for algo in ("star", "doubling", "ring"):  # and every rank holds the same bits
        assert len({sums[algo] for _, sums in results}) == 1, algo


def counters(group):
    t = torch.zeros(250_000)
    out = {}
    for algo in ("star", "doubling", "ring"):
        group.reset()
        all_reduce(group, t, algo=algo)
        out[algo] = (group.messages, group.rounds, group.sent)
    return out


def test_counters_equal_the_formulas_of_s14():
    counts = load("s14_counts.py")["counts"]
    results = in_world(4, counters)
    for algo in ("star", "doubling", "ring"):
        messages = sum(r[algo][0] for r in results)
        rounds = max(r[algo][1] for r in results)
        sent = max(r[algo][2] for r in results)
        assert (messages, rounds, sent) == counts(algo, 4, 1_000_000), algo


def mutant_ring(group, t):
    """The ring reduce-scatter with its chunk index off by one, then lab's all-gather of the chunks."""
    rank, world = group.rank, group.world
    chunks = [c.clone() for c in torch.tensor_split(t, world)]
    for step in range(world - 1):
        out, into = (rank - step) % world, (rank - step - 1) % world  # should be rank - step - 1 and rank - step - 2
        chunks[into] = chunks[into] + exchange(group, (rank + 1) % world, chunks[out], (rank - 1) % world, chunks[into])
    return chunks[rank]


def test_a_ring_with_an_off_by_one_index_is_wrong():
    def check(group):
        inputs = seeded(group.world)
        total = sum(inputs[1:], inputs[0].clone())
        mine = mutant_ring(group, inputs[group.rank])
        return torch.allclose(mine, torch.tensor_split(total, group.world)[group.rank], atol=1e-5)

    assert not any(in_world(4, check))


@pytest.mark.parametrize("world", [3, 4])
def test_the_ring_of_s13_is_correct_and_identical(world):
    results = load("s13_ring.py")["run"](world, STEP_PORT)
    for name in ("star", "doubling", "ring"):
        rows = [r[name] for r in results]
        assert all(row[4] for row in rows), name
        assert len({row[5] for row in rows}) == 1, name


def test_doubling_at_three_ranks_crashes_and_folding_fixes_it():
    crashed = load("s11_doubling_three.py")["run"](3, STEP_PORT)
    assert any(isinstance(r, str) and r.startswith("KeyError: 3") for r in crashed), crashed
    folded = load("s12_fold.py")["run"](3, STEP_PORT)
    assert all(r["doubling"][4] for r in folded)


def test_the_threaded_swap_goes_through_where_the_plain_one_hangs():
    """s04 at 8 MB. Whether s03 hangs at 8 MB depends on the machine's buffers, so CI does not assert it."""
    _, codes = load("s04_swap_fixed.py")["swap"](8_000_000, SWAP_PORT)
    assert codes == [0, 0]


def test_the_crossover_is_where_ring_and_doubling_cost_the_same():
    model = load("s17_model.py")
    for world in (4, 8, 64, 1024):
        n = model["crossover"](world)
        assert math.isclose(model["cost"]("ring", world, n), model["cost"]("doubling", world, n), rel_tol=1e-12)
        assert model["cost"]("ring", world, 2 * n) < model["cost"]("doubling", world, 2 * n)
