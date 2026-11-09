"""What the chapter claims, on two ranks and a few steps: this is what CI checks. No test here reads a timing. Ports 29631 to 29639."""
import ast
from pathlib import Path

import torch
from torch.utils.data import DistributedSampler

HERE = Path(__file__).resolve().parents[1]


def load(step, **override):
    """A step's definitions and the code before its last definition; `override` replaces names in it."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


def run_with(step, port, steps):
    space = load(step)
    space["STEPS"] = steps  # read by the worker at call time
    return space["run"](2, port)


def test_one_seed_keeps_the_replicas_equal():
    results = run_with("s01_table_run.py", 29631, 5)
    assert results[0][1] == results[1][1] and results[0][2] == results[1][2]


def test_a_seed_per_rank_and_a_rank_0_schedule_split_them():
    assert len({r[1] for r in run_with("s02_seeds.py", 29632, 5)}) == 2
    assert len({r[1] for r in run_with("s03_sched.py", 29633, 5)}) == 2


def test_averaged_statistics_are_equal_everywhere():
    results = run_with("s11_syncbn.py", 29634, 5)
    assert results[0][1] == results[1][1] and results[0][2] == results[1][2] and results[0][3] == results[1][3]
    own = run_with("s10_buffers.py", 29636, 5)
    assert own[0][1] == own[1][1] and own[0][2] != own[1][2]


def test_sampler_pads_with_the_first_indices():
    shares = [list(DistributedSampler(range(10), num_replicas=4, rank=r, shuffle=False)) for r in range(4)]
    assert shares == [[0, 4, 8], [1, 5, 9], [2, 6, 0], [3, 7, 1]]
    dropped = [list(DistributedSampler(range(10), num_replicas=4, rank=r, shuffle=False, drop_last=True)) for r in range(4)]
    assert sorted(k for s in dropped for k in s) == list(range(8))


def test_set_epoch_changes_the_order():
    s = DistributedSampler(range(64), num_replicas=4, rank=1, seed=0)
    first = list(s)
    assert list(s) == first  # no set_epoch: the same order again
    s.set_epoch(1)
    assert list(s) != first


def test_masking_gives_the_mean_at_every_world():
    space = load("s09_drop_last.py")
    true = space["loss"].mean().item()
    for world in range(1, 9):
        mean, count = space["evaluate"](world, "mask")
        assert count == 10 and abs(mean - true) < 1e-6
    assert abs(space["evaluate"](3, "pad")[0] - true) > 0.05 and space["evaluate"](3, "drop")[1] == 9


def test_parameter_order_follows_registration():
    space = load("s12_param_order.py")
    a, b = space["Net"](["first", "second", "third"]), space["Net"](["third", "first", "second"])
    named_a, named_b = dict(a.named_parameters()), dict(b.named_parameters())
    assert all(torch.equal(named_a[k], named_b[k]) for k in named_a)  # the same weights by name
    flat_a = torch.cat([p.flatten() for p in a.parameters()])
    flat_b = torch.cat([p.flatten() for p in b.parameters()])
    assert flat_a.shape == flat_b.shape and not torch.equal(flat_a, flat_b)  # same length, so nothing raises


def test_shared_masks_correlate_the_ranks():
    space = load("s05_dropout.py")
    g = space["mean_gradient"]
    assert torch.equal(g([7] * 4), g([7] * 4)) and not torch.equal(g([7] * 4), g([28, 29, 30, 31]))
