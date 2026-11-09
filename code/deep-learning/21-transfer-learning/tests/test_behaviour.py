"""Loading, freezing, parameter groups and the canvas, on random tensors: no download, no source run."""
import ast
from pathlib import Path

import pytest
import torch
from lab.images import on_canvas
from lab.nets import small_resnet

STEPS = Path(__file__).resolve().parents[1] / "steps"
KEEP = ast.FunctionDef | ast.ClassDef | ast.Import | ast.ImportFrom


def defs(step, **names):
    """The step's imports and functions, compiled without its module code."""
    tree = ast.parse((STEPS / f"{step}.py").read_text(encoding="utf8"))
    tree.body = [node for node in tree.body if isinstance(node, KEEP)]
    namespace = dict(names)
    exec(compile(tree, step, "exec"), namespace)  # noqa: S102
    return namespace


def backbone_weights(seed=0):
    """A source network's state dict without its head, as source_task.py saves it."""
    torch.manual_seed(seed)
    model = small_resnet(1, num_classes=5)
    return {k: v for k, v in model.state_dict().items() if not k.startswith("8.")}


def data(n=64, size=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 1, size, size, generator=g), torch.randint(5, (n,), generator=g)


# the canvas


def test_on_canvas_keeps_every_pixel_and_moves_the_item():
    x = torch.rand(50, 1, 28, 28) + 0.1  # no zero pixel, so the item's extent is its box
    out = on_canvas(x, 40, seed=1)
    assert out.shape == (50, 1, 40, 40)
    assert torch.allclose(out.sum((1, 2, 3)), x.sum((1, 2, 3)))
    corners = set()
    for image in out:
        rows, cols = image[0].sum(1).nonzero(), image[0].sum(0).nonzero()
        assert rows.max() - rows.min() == 27 and cols.max() - cols.min() == 27
        corners.add((rows.min().item(), cols.min().item()))
    assert len(corners) > 25 and all(0 <= r <= 12 and 0 <= c <= 12 for r, c in corners)


def test_on_canvas_reaches_every_corner_offset():
    x = torch.ones(2000, 1, 28, 28)
    out = on_canvas(x, 40, seed=5)
    tops = {int(image[0].sum(1).nonzero().min()) for image in out}
    assert tops == set(range(13))  # 0 to 40 - 28, both ends included


def test_a_canvas_of_the_image_size_is_the_identity():
    x = torch.rand(5, 1, 28, 28)
    assert torch.equal(on_canvas(x, 28, seed=3), x)


def test_on_canvas_is_seeded():
    x = torch.rand(20, 1, 28, 28)
    assert torch.equal(on_canvas(x, 40, seed=3), on_canvas(x, 40, seed=3))
    assert not torch.equal(on_canvas(x, 40, seed=3), on_canvas(x, 40, seed=4))


# loading


def test_a_strict_load_of_a_backbone_names_the_missing_head():
    model = small_resnet(1, num_classes=5)
    with pytest.raises(RuntimeError, match='Missing key\\(s\\) in state_dict: "8.weight", "8.bias"'):
        model.load_state_dict(backbone_weights())


def test_pretrained_loads_every_backbone_tensor_and_only_those():
    weights = backbone_weights(seed=3)
    model = defs("s04_features", weights=weights)["pretrained"]()
    for name, value in model.state_dict().items():
        if not name.startswith("8."):
            assert torch.equal(value, weights[name]), name


def test_pretrained_rejects_weights_with_a_layer_missing():
    weights = backbone_weights()
    del weights["3.conv1.weight"]
    with pytest.raises(AssertionError):
        defs("s04_features", weights=weights)["pretrained"]()


def test_features_are_the_head_input_and_leave_eval_mode_on():
    model = small_resnet(1, num_classes=5)
    x, _ = data(8)
    out = defs("s04_features")["features"](model, x)
    assert out.shape == (8, 64) and not out.requires_grad and not model.training
    assert torch.allclose(model[-1](out), model(x), atol=1e-6)


# freezing


def frozen_run(step, frozen):
    x, y = data()
    test_x, test_y = data(32, seed=2)
    names = defs(step, weights=backbone_weights(), test_x=test_x, test_y=test_y)
    model = names["pretrained"]()
    model[:-1].requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.Adam(model[-1].parameters(), lr=1e-2)
    names["train"](model, opt, x, y, epochs=1, frozen=model[:-1] if frozen else None)
    return [k for k, v in model.state_dict().items() if not torch.equal(v, before[k])]


def test_a_frozen_backbone_in_eval_mode_changes_nothing_but_the_head():
    assert frozen_run("s05_freeze", frozen=True) == ["8.weight", "8.bias"]


def test_a_frozen_backbone_in_training_mode_moves_its_running_statistics():
    changed = frozen_run("s05_freeze", frozen=False)
    assert "1.running_mean" in changed and "1.running_var" in changed
    assert not any(k.endswith(("weight", "bias")) and not k.startswith("8.") for k in changed)


def test_parameter_groups_give_the_head_and_the_backbone_their_own_rates():
    model = small_resnet(1, num_classes=5)
    groups = [{"params": model[-1].parameters(), "lr": 1e-2}, {"params": model[:-1].parameters(), "lr": 1e-4}]
    opt = torch.optim.Adam(groups)
    x, y = data(16)
    torch.nn.functional.cross_entropy(model(x), y).backward()
    head, conv = model[-1].weight.detach().clone(), model[0].weight.detach().clone()
    opt.step()
    # Adam's first step moves each weight by about its rate, whatever the gradient's size
    assert (model[-1].weight - head).abs().max().item() == pytest.approx(1e-2, rel=1e-3)
    assert (model[0].weight - conv).abs().max().item() == pytest.approx(1e-4, rel=1e-3)


def test_an_optimiser_built_while_frozen_never_moves_the_backbone():
    x, y = data()
    test_x, test_y = data(32, seed=2)
    names = defs("s10_stale", weights=backbone_weights(), test_x=test_x, test_y=test_y)
    model = names["pretrained"]()
    start = [p.detach().clone() for p in model[:-1].parameters()]
    model[:-1].requires_grad_(False)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    names["train"](model, opt, x, y, epochs=1, frozen=model[:-1])
    model[:-1].requires_grad_(True)
    names["train"](model, opt, x, y, epochs=1)
    assert names["moved"](model, start) == 0.0
    assert all(p.grad is not None for p in model[:-1].parameters())  # gradients computed, never used
    rebuilt = torch.optim.Adam(model.parameters(), lr=1e-3)
    names["train"](model, rebuilt, x, y, epochs=1)
    assert names["moved"](model, start) > 0


def test_moved_is_relative_to_the_starting_size():
    model = small_resnet(1, num_classes=5)
    moved = defs("s07_fine_tune")["moved"]
    start = [p.detach().clone() for p in model[:-1].parameters()]
    assert moved(model, start) == 0.0
    with torch.no_grad():
        for p in model[:-1].parameters():
            p.mul_(1.1)
    assert moved(model, start) == pytest.approx(0.1, rel=1e-5)


def test_the_digits_split_of_s14():
    from lab.images import load_digits
    train_x, train_y, test_x, test_y = load_digits()
    assert (train_y < 7).sum() == 972 and (train_y >= 7).sum() == 428 and (test_y >= 7).sum() == 105
