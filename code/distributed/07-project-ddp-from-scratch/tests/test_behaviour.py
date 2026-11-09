"""What the chapter claims, on short runs: this is what CI checks. No test here reads a timing. Ports 29654 to 29659.

The last step's file holds lab.ddp's functions; the first test compares them through Python's syntax trees. The arrival-order
mutant is a race, which a short run may by chance not show: that test is marked `reference`.
"""
import ast
import socket
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
LAB = HERE.parents[2] / "code" / "lab" / "ddp.py"


def load(step, **override):
    """A step's definitions and the code before its last definition; `override` replaces names in it."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


def definitions(path):
    tree = ast.parse(path.read_text(encoding="utf8"))
    return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)}


def test_the_last_step_is_lab_ddp():
    lab, ours = definitions(LAB), definitions(HERE / "steps" / "s14_acceptance.py")
    assert set(lab) == {"PeerLost", "Group", "connect", "_read", "_send", "_recv", "all_reduce_mean", "global_batch", "digest",
                        "agree"}
    assert all(ours[name] == dump for name, dump in lab.items())


def test_frames_survive_a_stream():
    space = load("s01_frames.py")
    a, b = socket.socketpair()
    for payload in (b"", b"x", bytes(range(256)) * 10):
        space["_send"](a, payload)
        assert space["_recv"](b) == payload
    a.close()
    with pytest.raises(space["PeerLost"], match="connection closed"):
        space["_recv"](b)


def short(step, **override):
    space = load(step)
    space.update({"STEPS": 50, "RECORD": (50,), **override})
    return space


def test_rank_order_repeats_and_matches_one_process():
    space = short("s14_acceptance.py")
    one = space["train"](lambda model, step: None, 1, 0)
    first, second = space["run"](4, 29654), space["run"](4, 29654)
    assert (first[0][1][50] == second[0][1][50]).all()
    assert all((k[50] == first[0][1][50]).all() for _, k in first)
    assert abs(first[0][1][50] - one[50]).max() < space["TOLERANCE"]
    assert sorted(w for _, k in first for w in k["windows"]) == one["windows"]


def test_sum_instead_of_mean_fails_against_one_process():
    space = short("s14_acceptance.py")
    mean = space["all_reduce_mean"]

    def summed(group, parameters):
        parameters = list(parameters)
        mean(group, parameters)
        for p in parameters:
            p.grad.mul_(group.world)

    space["all_reduce_mean"] = summed
    one = space["train"](lambda model, step: None, 1, 0)
    four = space["run"](4, 29655)[0][1]
    assert abs(four[50] - one[50]).max() > space["TOLERANCE"]


def test_one_slice_fails_the_data_check():
    space = short("s14_acceptance.py", STEPS=1, RECORD=(1,))
    batch = space["global_batch"]
    space["global_batch"] = lambda data, g, world, per_rank, block, rank: batch(data, g, world, per_rank, block, 0)
    one = load("s14_acceptance.py", STEPS=1, RECORD=(1,))["train"](lambda model, step: None, 1, 0)
    four = space["run"](4, 29656)
    assert sorted(w for _, k in four for w in k["windows"]) != one["windows"]


@pytest.mark.reference
def test_arrival_order_fails_the_repeat():
    space = short("s14_acceptance.py")
    space["all_reduce_mean"] = load("s04_allreduce_first.py")["all_reduce_mean"]
    runs = [space["run"](4, 29657)[0][1][50] for _ in range(3)]
    assert len({r.tobytes() for r in runs}) > 1


def test_a_lost_peer_raises():
    space = short("s14_acceptance.py")
    outcomes = [o for _, o in space["run"](4, 29658, target=space["dying_worker"])]
    assert outcomes[3] == "died" and all(o.startswith("PeerLost") for o in outcomes[:3])


def test_an_unused_parameter_has_no_gradient():
    model = torch.nn.Linear(2, 1)
    model.unused = torch.nn.Parameter(torch.zeros(3))
    model(torch.ones(1, 2)).sum().backward()
    with pytest.raises(AttributeError, match="'NoneType' object has no attribute 'reshape'"):
        torch.cat([p.grad.reshape(-1) for p in model.parameters()])


def test_global_batch_slices_the_one_process_batch():
    space = load("s14_acceptance.py")
    data = torch.arange(1000)
    whole = space["global_batch"](data, torch.Generator().manual_seed(5), 1, 32, 8, 0)[0]
    parts = [space["global_batch"](data, torch.Generator().manual_seed(5), 4, 8, 8, r)[0] for r in range(4)]
    assert torch.equal(torch.cat(parts), whole)
