"""The chapter's cells, tasks and tools, read from the steps without running them, on small random tensors."""
import ast
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

STEPS = Path(__file__).resolve().parents[1] / "steps"
KEEP = ast.FunctionDef | ast.ClassDef | ast.Import | ast.ImportFrom


def defs(step, **names):
    """The step's functions and classes, compiled without its module code, with `names` as their globals."""
    tree = ast.parse((STEPS / f"{step}.py").read_text(encoding="utf8"))
    tree.body = [node for node in tree.body if isinstance(node, KEEP)]
    namespace = dict(names)
    exec(compile(tree, step, "exec"), namespace)  # noqa: S102
    return namespace


def test_embedding_is_a_one_hot_product_and_gets_gradient_only_where_used():
    torch.manual_seed(0)
    table = nn.Embedding(7, 4)
    ids = torch.tensor([[1, 1, 5]])
    assert torch.equal(F.one_hot(ids, 7).float() @ table.weight, table(ids))
    table(ids).sum().backward()
    assert table.weight.grad.sum(dim=1).tolist() == [0, 8, 0, 0, 0, 4, 0]


def test_cell_by_hand_matches_nn_rnn_for_any_weights():
    torch.manual_seed(3)
    rnn = nn.RNN(3, 5, batch_first=True)
    names = defs("s02_cell", W_xh=rnn.weight_ih_l0, W_hh=rnn.weight_hh_l0, b=rnn.bias_ih_l0 + rnn.bias_hh_l0)
    x = torch.randn(2, 7, 3)
    h, states = torch.zeros(2, 5), []
    for t in range(7):
        h = names["cell"](x[:, t], h)
        states.append(h)
    assert torch.allclose(torch.stack(states, 1), rnn(x)[0], atol=1e-6)


def test_gradient_through_time_is_bounded_by_the_radius_power():
    """With tanh' <= 1 and W = rho Q, |dL/dh_t| <= rho^lag |dL/dh_T|."""
    torch.manual_seed(0)
    hidden, steps = 8, 30
    Q, _ = torch.linalg.qr(torch.randn(hidden, hidden))
    for rho in (0.5, 0.9):
        W = rho * Q
        h, states = torch.zeros(1, hidden, requires_grad=True), []
        for _ in range(steps):
            h = torch.tanh(torch.randn(1, hidden) * 0.1 + h @ W.T)
            h.retain_grad()
            states.append(h)
        h.sum().backward()
        top = states[-1].grad.norm().item()
        for lag in (1, 5, 20):
            assert states[-1 - lag].grad.norm().item() <= rho**lag * top * (1 + 1e-5)


def test_clip_by_hand_equals_torch_and_leaves_small_gradients_alone():
    clip = defs("s07_clip")["clip"]
    torch.manual_seed(0)
    for max_norm in (0.1, 1e6):
        a, b = nn.Linear(5, 3), nn.Linear(5, 3)
        b.load_state_dict(a.state_dict())
        x = torch.randn(4, 5)
        a(x).pow(2).sum().backward()
        b(x).pow(2).sum().backward()
        total = clip(a.parameters(), max_norm)
        torch_total = torch.nn.utils.clip_grad_norm_(b.parameters(), max_norm)
        assert total == pytest.approx(torch_total.item(), rel=1e-6)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.allclose(p.grad, q.grad, atol=1e-7)
        joint = math.sqrt(sum(p.grad.norm().item() ** 2 for p in a.parameters()))
        assert joint == pytest.approx(min(total, max_norm), rel=1e-5)


def test_delay_batches_put_the_value_first_and_go_last():
    names = defs("s08_delay", VALUES=8, NOISE=8, GO=16)
    x, y = names["delay_batch"](12, 50, torch.Generator().manual_seed(0))
    assert x.shape == (50, 13) and torch.equal(x[:, 0], y)
    assert (y < 8).all() and ((x[:, 1:-1] >= 8) & (x[:, 1:-1] < 16)).all() and (x[:, -1] == 16).all()


def test_lstm_by_hand_matches_nn_lstm():
    torch.manual_seed(5)
    lstm = nn.LSTM(3, 4, batch_first=True)
    W = torch.cat([lstm.weight_ih_l0, lstm.weight_hh_l0], dim=1)
    names = defs("s09_lstm_by_hand", W=W, b=lstm.bias_ih_l0 + lstm.bias_hh_l0)
    x = torch.randn(2, 6, 3)
    h, c, outs = torch.zeros(2, 4), torch.zeros(2, 4), []
    for t in range(6):
        h, c = names["lstm_cell"](x[:, t], h, c)
        outs.append(h)
    out, (_, last_c) = lstm(x)
    assert torch.allclose(torch.stack(outs, 1), out, atol=1e-6) and torch.allclose(c, last_c[0], atol=1e-6)


def test_padding_mask_ignores_pad_targets():
    logits = torch.randn(2, 5, 4)
    y = torch.tensor([[1, 2, 3, 3, 3], [0, 3, 3, 3, 3]])  # 3 plays PAD
    masked = F.cross_entropy(logits.reshape(-1, 4), y.reshape(-1), ignore_index=3)
    real = torch.cat([logits[0, :2], logits[1, :1]])
    assert torch.allclose(masked, F.cross_entropy(real, torch.tensor([1, 2, 0])))
