"""The chapter's blocks and networks, read from the steps without running them, on random tensors."""
import ast
from pathlib import Path

import pytest
import torch
from lab.nets import ResidualBlock, small_resnet
from torch import nn

STEPS = Path(__file__).resolve().parents[1] / "steps"
KEEP = ast.FunctionDef | ast.ClassDef | ast.Import | ast.ImportFrom


def defs(step, **names):
    """The step's functions and classes, compiled without its module code, with `names` as their globals."""
    tree = ast.parse((STEPS / f"{step}.py").read_text(encoding="utf8"))
    tree.body = [node for node in tree.body if isinstance(node, KEEP)
                 and not (isinstance(node, ast.ImportFrom) and node.module == "lab.images")]
    namespace = dict(names)
    exec(compile(tree, step, "exec"), namespace)  # noqa: S102
    return namespace


def data(n=96, side=14, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 1, side, side, generator=g), torch.randint(0, 10, (n,), generator=g)


def test_field_and_weights_of_stacks():
    names = defs("s01_vgg", C=4)
    conv, count, field = names["conv"], names["count"], names["field"]
    assert field(conv(5)) == 5 and field(nn.Sequential(conv(3), nn.ReLU(), conv(3))) == 5
    assert field(nn.Sequential(conv(3), nn.ReLU(), conv(3), nn.ReLU(), conv(3))) == 7
    assert count(conv(7)) == 49 * 16 and count(nn.Sequential(conv(3), conv(3), conv(3))) == 27 * 16


def test_averaging_head_runs_at_any_size_and_flattening_does_not():
    names = defs("s02_head")
    model = names["averaged"]()
    assert names["count"](model[-1]) == 330
    for side in (28, 36, 64):
        assert model(torch.zeros(2, 1, side, side)).shape == (2, 10)
    flat = defs("s02_head")["small_cnn"](1, 10)
    with pytest.raises(RuntimeError):
        flat(torch.zeros(1, 1, 36, 36))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_network_has_six_n_plus_two_weight_layers(n):
    for step in ("s03_plain", "s07_residual"):
        model = defs(step)["net"](n)
        weight_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d | nn.Linear)
                         and getattr(m, "kernel_size", (3, 3)) != (1, 1)]
        assert len(weight_layers) == 6 * n + 2
        assert model(data(4)[0]).shape == (4, 10)


def test_identity_block_passes_non_negative_input_and_only_that():
    names = defs("s04_identity")
    block = names["Block"](8, 8)
    names["make_identity"](block)
    block.eval()
    g = torch.Generator().manual_seed(1)
    h = torch.relu(torch.randn(4, 8, 7, 7, generator=g))
    with torch.no_grad():
        assert torch.equal(block(h), h)
        signed = torch.randn(4, 8, 7, 7, generator=g)
        assert (block(signed) - signed).abs().max() > 0.5


def test_skip_across_a_change_of_shape_crashes_and_the_projection_fixes_it():
    crash = defs("s05_skip_crash")["Block"](8, 16, stride=2)
    with pytest.raises(RuntimeError, match="must match"):
        crash(torch.zeros(2, 8, 14, 14))
    Block = defs("s06_projection")["Block"]
    block = Block(8, 16, stride=2)
    assert isinstance(block.shortcut, nn.Sequential)
    assert block(torch.rand(2, 8, 14, 14)).shape == (2, 16, 7, 7)
    assert isinstance(Block(8, 8).shortcut, nn.Identity)
    plain = Block(8, 16, stride=2, plain=True)
    assert isinstance(plain.shortcut, nn.Identity), "a plain block must own no unused projection"


def test_residual_and_plain_differ_by_the_added_input_only():
    Block = defs("s07_residual")["Block"]
    torch.manual_seed(0)
    residual = Block(8, 8)
    torch.manual_seed(0)
    plain = Block(8, 8, plain=True)
    residual.eval()
    plain.eval()
    x = torch.rand(2, 8, 7, 7)
    with torch.no_grad():
        h = residual.bn2(residual.conv2(torch.relu(residual.bn1(residual.conv1(x)))))
        assert torch.allclose(residual(x), torch.relu(h + x))
        assert torch.allclose(plain(x), torch.relu(h))


def test_block_gradients_exist_for_every_block_of_both_networks():
    x, y = data()
    names = defs("s08_gradients", x=x, y=y)
    for plain in (True, False):
        torch.manual_seed(0)
        grads = names["block_grads"](names["net"](3, plain=plain))
        assert len(grads) == 9 and all(g > 0 for g in grads)


def test_relative_change_is_zero_for_identity_blocks_and_counts_shape_keeping_blocks():
    x, _ = data()
    names = defs("s09_start", x=x)
    torch.manual_seed(0)
    model = names["net"](3)
    assert len(names["relative_change"](model)) == 7
    for block in model:
        if isinstance(block, names["Block"]):
            nn.init.zeros_(block.bn2.weight)
            nn.init.zeros_(block.bn2.bias)
    model.eval()
    assert max(names["relative_change"](model)) < 1e-6


def test_a_training_mode_pass_moves_batch_norm_statistics():
    names = defs("s07_residual")
    model = names["net"](1)
    before = model[1].running_mean.clone()
    with torch.no_grad():
        model(data()[0] + 1.0)
    assert not torch.equal(before, model[1].running_mean)


def test_lab_small_resnet():
    assert sum(p.numel() for p in small_resnet(1).parameters()) == 77754
    assert sum(p.numel() for p in small_resnet(3).parameters()) == 272186
    for side in (28, 36):
        assert small_resnet(1)(torch.zeros(2, 1, side, side)).shape == (2, 10)
    plain = small_resnet(1, plain=True)
    assert all(isinstance(b.shortcut, nn.Identity) for b in plain if isinstance(b, ResidualBlock))
    bare = small_resnet(1, norm=False)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in bare.modules())
    x, y = data(16, 28)
    torch.nn.functional.cross_entropy(plain(x), y).backward()
    assert all(p.grad is not None for p in plain.parameters())
