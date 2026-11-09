"""What the chapter claims, on two-rank worlds and short runs: this is what CI checks. No test here reads a timing.

Ports: our mesh at 29582-29583 (two ranks listen on port and port + 1), gloo groups at 29586-29589.
"""
import ast
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
MESH = 29582


def load(step, **override):
    """A step's definitions and constants, without its experiment; `override` replaces names in it."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]  # the experiment is what follows the last definition
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


def accumulated(step, steps, slices):
    """One process that adds the gradients of equal slices of each global batch, as in exercises/same_sums.py."""
    model = step["make_model"]()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    for _ in range(steps):
        x, y = step["global_batch"](step["train_data"], g, 1, step["BATCH"], step["BLOCK"], 0)
        opt.zero_grad()
        for xs, ys in zip(x.chunk(slices), y.chunk(slices), strict=True):
            (F.cross_entropy(model(xs).flatten(0, 1), ys.flatten()) / slices).backward()
        opt.step()
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def test_the_ledger_counts_what_autograd_keeps():
    step = load("s01_ledger.py")
    held = step["ledger"](8)
    assert held == {"weights": 1_074_688, "gradients": 1_074_688, "Adam state": 2_149_588, "activations": 10_793_476}
    assert step["ledger"](2)["activations"] == 2_698_756


def test_every_stage_trains_the_same_weights_and_holds_what_it_should():
    step = load("s06_against_one.py", STEPS=3)
    one = accumulated(step, 3, 2)
    seen = set()
    for stage, weights, grads, sent in ((1, 1_074_688, 1_074_688, 1_074_688), (2, 1_074_688, 611_072, 1_074_688),
                                        (3, 736_256, 611_072, 1_538_304)):
        results = step["run"](2, MESH, stage)
        fingerprint, peak, bytes_sent, w = results[0]
        assert results[1][0] == fingerprint and bytes_sent == sent
        assert (peak["weights"], peak["gradients"], peak["Adam state"]) == (weights, grads, 1_074_712)
        assert torch.equal(torch.from_numpy(w), one)  # at two ranks, the sums of two halves, bit for bit
        seen.add(fingerprint)
    assert len(seen) == 1


def test_a_shard_offset_off_by_one_is_caught():
    step = load("s05_weights_sharded.py", STEPS=2)
    padded = step["padded"]
    right = step["run"](2, MESH, 2)[0][0]
    step["padded"] = lambda tensors, world: torch.roll(padded(tensors, world), 1)
    assert step["run"](2, MESH, 2)[0][0] != right


def test_a_local_slice_in_place_of_the_all_gather_fails_on_shapes():
    step = load("s05_weights_sharded.py", all_gather=lambda group, t: t)
    group = types.SimpleNamespace(rank=0, world=2)
    zero = step["Zero"](step["make_model"](), group, 3)
    with pytest.raises(RuntimeError):
        zero.gather(1)


def test_fully_shard_by_block_gathers_a_block_and_the_root_alone_gathers_everything():
    by_block = load("s07_fully_shard.py")["run"](2, 29586)
    root_only = load("s08_root_only.py")["run"](2, 29587)
    for (refused, kind, shape, local, most, _), whole in zip(by_block, root_only, strict=True):
        assert refused.startswith("RuntimeError: FSDP needs a non-CPU accelerator device")
        assert kind == "DTensor" and shape == (64, 64) and local == (32, 64)
        assert most == 119_488 and whole[4] == 268_672
    assert by_block[0][5] == root_only[0][5]


def test_full_tensor_on_one_rank_times_out_everywhere():
    for *_, status in load("s09_full_tensor.py")["run"](2, 29588):
        assert status.startswith("RuntimeError after")


def test_tensor_parallel_block_matches_the_whole_block():
    for apart in load("s11_row.py")["run"](2, 29589):
        assert apart["output"] < 1e-5 and max(apart.values()) < 1e-5
    step = load("s12_tp_seed.py", STEPS=3)
    assert step["run"](2, 29589, False)[0][0] == [256, 256]
    assert step["run"](2, 29589, True)[0][0] == [128, 128]


def test_checkpoint_keeps_less_and_gives_the_same_gradients():
    step = load("s13_activation.py")
    plain, grads, _ = step["measure"](False, repeats=1)
    kept, grads_ck, _ = step["measure"](True, repeats=1)
    assert (plain, kept) == (10_793_476, 1_847_812) and torch.equal(grads, grads_ck)


def test_checkpoint_without_the_rng_state_gets_another_mask():
    text = (HERE / "steps" / "s14_activation_rng.py").read_text(encoding="utf8")
    space = {"__name__": "s14"}
    exec(compile(text.split("\nplain = ")[0], "s14", "exec"), space)
    from torch.utils.checkpoint import checkpoint

    plain = space["gradients"](space["block"])
    for preserve, same in ((True, True), (False, False)):
        ck = space["gradients"](lambda x, p=preserve: checkpoint(space["block"], x, use_reentrant=False,
                                                                  preserve_rng_state=p))
        assert torch.equal(ck, plain) == same
