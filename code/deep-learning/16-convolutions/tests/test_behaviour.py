"""The chapter's functions, read from the steps without running them, on generated images and the digits."""
import ast
import itertools
from pathlib import Path

import pytest
import torch
from lab.images import load_digits
from lab.nets import small_cnn
from scipy.signal import convolve2d
from torch import nn
from torch.nn import functional as F

STEPS = Path(__file__).resolve().parents[1] / "steps"


def defs(step, **names):
    """The step's functions, compiled without its module code, with `names` as their globals."""
    tree = ast.parse((STEPS / f"{step}.py").read_text(encoding="utf8"))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef | ast.Import | ast.ImportFrom)
                 and not (isinstance(node, ast.ImportFrom) and node.module == "lab.images")]
    namespace = dict(names)
    exec(compile(tree, step, "exec"), namespace)  # noqa: S102
    return namespace


def blob(side=12, row=5, col=4):
    image = torch.zeros(1, 1, side, side)
    image[0, 0, row:row + 2, col:col + 3] = 1.0
    return image


def test_slide_is_conv2d_and_conv2d_is_correlation():
    slide = defs("s03_by_hand")["slide"]
    g = torch.Generator().manual_seed(0)
    image, kernel = torch.randn(7, 9, generator=g), torch.randn(3, 3, generator=g)
    by_conv = F.conv2d(image[None, None], kernel[None, None])[0, 0]
    assert slide(image, kernel).shape == (5, 7)
    assert torch.allclose(slide(image, kernel), by_conv, atol=1e-5)
    flipped = F.conv2d(image[None, None], kernel.flip(0, 1)[None, None])[0, 0]
    true_convolution = torch.from_numpy(convolve2d(image.numpy(), kernel.numpy(), mode="valid"))
    assert torch.allclose(flipped, true_convolution, atol=1e-5)
    assert not torch.allclose(by_conv, true_convolution, atol=1e-2)
    patches = F.unfold(image[None, None], 3)
    assert torch.allclose((kernel.flatten() @ patches[0]).reshape(5, 7), by_conv, atol=1e-5)


def test_output_size_formula_matches_conv2d_and_a_formula_without_dilation_does_not():
    out_size = defs("s05_output_size")["out_size"]
    wrong = lambda n, k, s, p, d: (n + 2 * p - k) // s + 1  # noqa: E731
    caught = False
    for n, k, s, p, d in itertools.product((5, 8, 11), (1, 3, 5), (1, 2), (0, 2), (1, 3)):
        if out_size(n, k, s, p, d) < 1:
            with pytest.raises(RuntimeError):
                F.conv2d(torch.zeros(1, 1, n, n), torch.zeros(1, 1, k, k), stride=s, padding=p, dilation=d)
            continue
        got = F.conv2d(torch.zeros(1, 1, n, n), torch.zeros(1, 1, k, k), stride=s, padding=p, dilation=d).shape[-1]
        assert got == out_size(n, k, s, p, d)
        caught |= got != wrong(n, k, s, p, d)
    assert caught


def test_small_cnn_shapes_parameters_and_the_stale_flatten():
    assert sum(p.numel() for p in small_cnn(1, 10).parameters()) == 20_490
    assert small_cnn(3, 10, size=32)(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
    assert small_cnn(1, 10, size=8)(torch.zeros(2, 1, 8, 8)).shape == (2, 10)
    deeper = nn.Sequential(*small_cnn(1, 10)[:6], nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                           *small_cnn(1, 10)[6:])
    with pytest.raises(RuntimeError, match=r"\(64x288 and 1568x10\)"):
        deeper(torch.zeros(64, 1, 28, 28))


def test_the_shift_moves_the_centre_and_the_wrong_shift_does_not():
    right = defs("s01_shift_mlp", F=F)["shift"]
    wrong = defs("s02_wrong_shift", F=F)
    centre = wrong["centre"]
    image = blob()
    for dx in (1, 2, 3):
        assert (centre(right(image, dx)) - centre(image)).item() == pytest.approx(dx)
        assert torch.equal(wrong["shift"](image, dx), image)
        assert right(image, dx).shape == image.shape
    edge = blob(col=9)
    assert (centre(right(edge, 2)) - centre(edge)).item() < 2  # cropping at the right edge moves it less


def test_circular_padding_is_equivariant_and_zero_padding_only_at_the_seams():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 20, 20)
    gap_per_column = defs("s10_equivariance", x=x)["gap_per_column"]
    for dx in (1, 3, 5):
        torch.manual_seed(1)
        circular = nn.Conv2d(1, 4, 3, padding=1, padding_mode="circular")
        assert gap_per_column(circular, dx).max() < 1e-6
        zeros = nn.Conv2d(1, 4, 3, padding=1)
        off = set((gap_per_column(zeros, dx) > 1e-6).nonzero().flatten().tolist())
        assert off and off <= {0, dx - 1, dx, 19}


def test_max_pooling_is_equivariant_to_even_shifts_only_and_the_mean_of_a_convolution_to_all():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 16, 16)
    torch.manual_seed(1)
    conv = nn.Conv2d(1, 4, 3, padding=1, padding_mode="circular")
    pool = nn.Sequential(conv, nn.MaxPool2d(2))
    names = defs("s11_pooling", x=x)
    for dx in (1, 2, 3, 4):
        off = names["nearest_copy"](pool, dx)
        assert (off < 1e-6) == (dx % 2 == 0)
        assert names["average_gap"](conv, dx) < 1e-5


def test_receptive_field_formula_matches_a_gradient_and_a_wrong_product_does_not():
    receptive_field = defs("s12_receptive_field")["receptive_field"]
    wrong_caught = False
    for layers in ([(3, 1), (2, 2), (3, 1), (2, 2)], [(5, 2), (3, 1)], [(3, 2), (3, 2), (3, 1)], [(1, 1), (3, 1)]):
        torch.manual_seed(0)
        model = nn.Sequential(*(nn.Conv2d(1, 1, k, stride=s) for k, s in layers))
        x = torch.randn(3, 1, 41, 41, requires_grad=True)
        out = model(x)
        out[:, :, out.shape[2] // 2, out.shape[3] // 2].sum().backward()
        side = (x.grad.abs().sum(dim=(0, 1)) > 0).any(0).sum().item()
        assert side == receptive_field(layers)
        jump, r = 1, 1
        for k, s in layers:
            jump *= s
            r += (k - 1) * jump
        wrong_caught |= r != side
    assert wrong_caught


def test_two_dots_need_both_dots_and_a_field_of_eleven():
    two_dots = defs("s13_far_pixels")["two_dots"]
    images, labels = two_dots(2000, seed=0)
    rows, cols = torch.nonzero(images[:, 0] != 0, as_tuple=True)[1:]
    rows, cols = rows.reshape(-1, 2), cols.reshape(-1, 2)
    assert torch.equal(rows[:, 0], rows[:, 1]) and torch.equal(cols[:, 1] - cols[:, 0], torch.full((2000,), 10))
    left = images[torch.arange(2000), 0, rows[:, 0], cols[:, 0]]
    right = images[torch.arange(2000), 0, rows[:, 1], cols[:, 1]]
    assert torch.equal(labels, (left != right).long())
    for sign in (-1.0, 1.0):
        share = labels[left == sign].float().mean().item()
        assert 0.45 < share < 0.55  # one dot alone says nothing about the label
    assert 1 + 2 * 4 < 11 <= 1 + 2 * (1 + 2 + 4 + 8)


def test_reshape_scrambles_channels_last_and_permute_restores_them():
    g = torch.Generator().manual_seed(0)
    nchw = torch.rand(2, 3, 4, 5, generator=g)
    nhwc = nchw.permute(0, 2, 3, 1).contiguous()
    assert torch.equal(nhwc.permute(0, 3, 1, 2), nchw)
    scrambled = nhwc.reshape(2, 3, 4, 5)
    assert not torch.equal(scrambled, nchw)
    assert torch.equal(scrambled[0, 0, 0, :3], nchw[0, :, 0, 0])  # the first "channel" holds pixel 0's colours


def test_small_cnn_learns_the_digits():
    x, y, test_x, test_y = load_digits()
    torch.manual_seed(0)
    model = small_cnn(1, 10, size=8)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(15):
        for batch in torch.randperm(len(y)).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        assert (model(test_x).argmax(1) == test_y).float().mean().item() > 0.9
