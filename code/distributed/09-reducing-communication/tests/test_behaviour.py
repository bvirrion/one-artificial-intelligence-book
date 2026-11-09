"""What the chapter claims, on small runs: this is what CI checks. No test here reads a timing. Ports 29672 to 29679."""
import ast
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
PORT = 29676


def load(step, **override):
    """A step's definitions and the code before its last definition; `override` replaces names in it."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


def test_weights_averaged_every_step_equal_gradients_averaged():
    space = load("s03_local_h1.py", STEPS=20)
    grads, weights = space["run"](PORT), space["run"](PORT - 4, local=1)
    assert abs(grads[0][3] - weights[0][3]).max() < 1e-5
    assert all((w[3] == weights[0][3]).all() for w in weights)


def test_staleness_zero_is_plain_sgd_exactly():
    space = load("s12_staleness.py", STEPS=15)
    torch.manual_seed(0)
    model = space["TinyGPT"](space["tok"].vocab_size, d=32, block_size=32)
    opt = torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.9)
    g = torch.Generator().manual_seed(100)
    for _ in range(15):
        x, y = space["global_batch"](space["train_data"], g, 1, 32, 32, 0)
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    plain = space["evaluate"](model, space["val_data"], 32)[0]
    assert space["train"](0, 0.5, 0.9) == plain


def dense_sparse_mean(idx, values, n):
    """sparse_mean for one rank without sockets: the vector the pairs describe."""
    return torch.zeros(n).index_copy_(0, idx, values)


def test_error_feedback_conserves_the_gradient():
    """What was sent plus what is kept equals the sum of the gradients: nothing is lost, only delayed."""
    space = load("s07_error_feedback.py")
    space["sparse_mean"] = lambda group, idx, values, n: dense_sparse_mean(idx, values, n)
    state, sent, total = {}, torch.zeros(1000), torch.zeros(1000)
    gen = torch.Generator().manual_seed(0)
    for _ in range(50):
        grad = torch.randn(1000, generator=gen)
        sent += space["top_k_feedback"](None, grad, state)
        total += grad
    assert torch.allclose(sent + state["residual"], total, atol=1e-4)


def test_a_residual_never_subtracted_fails_conservation():
    """The mutant: keep everything, send the top 1 % too; the same values are sent again and again."""
    space = load("s07_error_feedback.py")
    space["sparse_mean"] = lambda group, idx, values, n: dense_sparse_mean(idx, values, n)

    def mutant(group, grad, state):
        total = state.get("residual", 0) + grad
        idx = total.abs().topk(max(1, int(0.01 * grad.numel()))).indices
        state["residual"] = total  # the bug: what is sent is never removed
        return space["sparse_mean"](group, idx, total[idx], grad.numel())

    state, sent, total = {}, torch.zeros(1000), torch.zeros(1000)
    gen = torch.Generator().manual_seed(0)
    for _ in range(50):
        grad = torch.randn(1000, generator=gen)
        sent += mutant(None, grad, state)
        total += grad
    assert not torch.allclose(sent + state["residual"], total, atol=1e-4)


def test_codecs_round_trip_on_one_rank():
    space = load("s08_quantise.py", WORLD=1)
    space["all_gather"] = lambda group, t: t  # one rank: the gathered bytes are its own
    grad = torch.randn(1000, generator=torch.Generator().manual_seed(1))
    q = space["int8_feedback"](None, grad, {})
    assert (q - grad).abs().max() <= grad.abs().max() / 127 / 2 + 1e-6
    s = space["sign"](None, grad, {})
    assert torch.equal(s, grad.abs().mean() * torch.where(grad >= 0, 1.0, -1.0))


def test_error_feedback_trains_below_top_k_alone():
    sys.path.insert(0, str(HERE / "exercises"))
    from ranks_in_one import run
    assert run("top 1 % + feedback", steps=60) < run("top 1 %", steps=60)
