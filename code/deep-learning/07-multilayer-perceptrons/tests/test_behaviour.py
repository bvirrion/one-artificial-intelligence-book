"""lab/nets.py, lab/images.py and the chapter's claims, on small runs."""
import pytest
import torch
from lab import images
from lab.nets import mlp
from torch import nn


def collapse(model):
    a, c = torch.eye(model[0].in_features), torch.zeros(model[0].in_features)
    for layer in model:
        a = layer.weight @ a
        c = layer.weight @ c + layer.bias
    return a, c


def test_mlp_shape_and_count():
    model = mlp((784, 256, 256, 10))
    assert sum(p.numel() for p in model.parameters()) == 269322
    assert isinstance(model[1], nn.ReLU) and isinstance(model[-1], nn.Linear) and len(model) == 5


def test_stack_without_activation_is_one_affine_map():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 8), nn.Linear(8, 8), nn.Linear(8, 2))
    a, c = collapse(model)
    x = torch.randn(32, 2)
    assert (model(x) - (x @ a.T + c)).abs().max() < 1e-5


def test_mutant_activation_breaks_the_collapse():
    torch.manual_seed(0)
    linear = nn.Sequential(nn.Linear(2, 8), nn.Linear(8, 8), nn.Linear(8, 2))
    a, c = collapse(linear)
    with_relu = nn.Sequential(linear[0], nn.ReLU(), linear[1], nn.ReLU(), linear[2])
    x = torch.randn(32, 2)
    assert (with_relu(x) - (x @ a.T + c)).abs().max() > 1e-2


def triangle(x):
    return 2 * torch.relu(x) - 4 * torch.relu(x - 0.5) + 2 * torch.relu(x - 1)


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_composition_doubles_the_pieces(k):
    x = torch.linspace(0, 1, 2**12 + 1, dtype=torch.float64)
    y = x
    for _ in range(k):
        y = triangle(y)
    slope = (y[1:] - y[:-1]) * 2**12
    assert 1 + int((slope[1:] - slope[:-1]).abs().gt(1e-6).sum()) == 2**k


def test_one_layer_has_at_most_width_plus_one_pieces():
    torch.manual_seed(0)
    model = mlp((1, 8, 1))
    x = torch.linspace(-50, 50, 2**16).unsqueeze(1)
    bits = model[0](x) > 0
    assert 1 + (bits[1:] != bits[:-1]).any(dim=1).sum().item() <= 9


def test_zero_start_stays_put():
    x, y = images.make_spirals(32, seed=0)
    model = mlp((2, 8, 8, 2))
    for p in model.parameters():
        nn.init.zeros_(p)
    nn.functional.cross_entropy(model(x), y).backward()
    assert model[0].weight.grad.abs().max() == 0 and model[2].weight.grad.abs().max() == 0


def test_flatten_crash():
    x, _, _, _ = images.load_digits()
    with pytest.raises(RuntimeError, match="cannot be multiplied"):
        mlp((64, 8, 10))(x[:4])
    assert mlp((64, 8, 10))(x[:4].flatten(1)).shape == (4, 10)


def test_digits_shape_range_and_split():
    tx, ty, vx, vy = images.load_digits()
    assert tx.shape == (1400, 1, 8, 8) and vx.shape == (397, 1, 8, 8)
    assert tx.dtype == torch.float32 and ty.dtype == torch.long and 0 <= tx.min() and tx.max() <= 1


def test_generated_images_repeat_and_are_learnable_in_shape():
    x, y = images.make_shapes(32, seed=3)
    assert x.shape == (32, 1, 16, 16) and 0 <= x.min() and x.max() <= 1 and y.max() < len(images.SHAPES)
    assert torch.equal(x, images.make_shapes(32, seed=3)[0])
    x, y = images.make_textures(16, seed=1)
    assert x.shape == (16, 3, 32, 32) and 0 <= x.min() and x.max() <= 1
    assert torch.equal(x, images.make_textures(16, seed=1)[0])
    assert not torch.equal(x, images.make_textures(16, seed=2)[0])


def test_missing_fashion_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(images, "CACHE", tmp_path)
    with pytest.raises(FileNotFoundError, match="fetch_data"):
        images.load_fashion()
