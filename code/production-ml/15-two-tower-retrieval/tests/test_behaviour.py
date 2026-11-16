"""What ch. 15 relies on, checked in CI on a small generated shop: each training example's
history is the user's earlier views, most recent first, without its own item; the towers
give unit vectors and ignore padding; the logQ loss is unchanged by a constant shift of
log q and equals the plain loss when q is uniform; the count of in-batch negatives matches
a brute-force count; search never returns a viewed item; and hidden ids fall back to the
shared row only in training."""
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
SMALL = "world = make_recsim(seed=5, users=300, items=400, days=40)"


def before_run(step, stop):
    """The step's definitions and data on a small shop, without its run."""
    src = (HERE / "steps" / f"{step}.py").read_text(encoding="utf8")
    src = src.replace("world = make_recsim(seed=0)", SMALL, 1)
    space: dict = {}
    exec(compile(src[:src.index(stop)], step, "exec"), space)
    return space


S = before_run("s07_index", "model = fit(in_batch_logq)")
F9 = before_run("s09_fresh_item", "known = ")


def test_examples_are_earlier_views():
    train, X, Y, PAD = S["train"], S["X"].numpy(), S["Y"].numpy(), S["PAD"]
    assert X.shape[1] == S["H"] and len(X) == len(Y)
    first = train.groupby("user").head(1)
    k = 0
    for items in train.groupby("user").item.apply(np.array):
        for t in range(1, len(items)):
            if items[t] in items[:t]:
                continue
            h = X[k][X[k] != PAD]
            assert Y[k] == items[t] and Y[k] not in h
            assert (h == items[:t][::-1][:S["H"]]).all()
            k += 1
    assert k == len(Y) and len(first) == train.user.nunique()


def test_towers_unit_vectors_and_padding():
    torch.manual_seed(0)
    model = S["Towers"]().eval()
    hist = S["X"][:8]
    with torch.no_grad():
        u, v = model.users(hist), model.items(torch.arange(S["N"]))
        wider = torch.cat([hist, torch.full((8, 5), S["PAD"])], 1)
        assert torch.allclose(model.users(wider), u, atol=1e-6)
    assert torch.allclose(u.norm(dim=1), torch.ones(8), atol=1e-5)
    assert torch.allclose(v.norm(dim=1), torch.ones(S["N"]), atol=1e-5)


def test_logq_loss_shift_and_uniform():
    torch.manual_seed(1)
    model = S["Towers"]()
    hist, y = S["X"][:64], S["Y"][:64]
    base = S["in_batch_logq"](model, hist, y)
    S["LOGQ"] = S["LOGQ"] + np.log(512.0)  # log(B q) instead of log q
    try:
        assert S["in_batch_logq"](model, hist, y).item() == pytest.approx(base.item(), rel=1e-5)
        S["LOGQ"] = torch.zeros_like(S["LOGQ"])
        assert S["in_batch_logq"](model, hist, y).item() == pytest.approx(S["in_batch"](model, hist, y).item(),
                                                                          rel=1e-6)
    finally:
        S["LOGQ"] = torch.tensor(np.log(np.maximum(S["count"], 1) / S["count"].sum()), dtype=torch.float32)
    logits = model.users(hist) @ model.items(torch.arange(S["N"])).T / S["TAU"]
    assert S["full_softmax"](model, hist, y).item() == pytest.approx(F.cross_entropy(logits, y).item(), rel=1e-6)


def test_negative_count():
    batch = 50
    neg, own = S["negatives"](batch=batch, seed=3)
    Y = S["Y"].numpy()
    rng = np.random.default_rng(3)
    want, hits = np.zeros(S["N"]), 0
    for b in np.array_split(rng.permutation(len(Y)), len(Y) // batch):
        for r in b:
            for c in b:
                if r != c:
                    want[Y[c]] += 1
                    hits += Y[c] == Y[r]
    assert (neg == want).all() and own == hits


def test_search_excludes_viewed_items():
    torch.manual_seed(2)
    model = S["Towers"]().eval()
    q, V = S["vectors"](model)
    top, _ = S["search"](S["ExactIndex"]().build(V), q, k=10)
    for r, u in enumerate(S["users"]):
        assert not np.isin(top[r], S["history"][u]).any()
    assert (top == S["top_k"](q @ V.T, 10)).mean() > 0.99


def test_hidden_ids_only_in_training():
    torch.manual_seed(4)
    model = F9["Towers"](drop=1.0)
    i = torch.arange(10)
    unknown = torch.full((10,), F9["UNKNOWN"])
    with torch.no_grad():
        assert torch.allclose(model.items(i), model.items(i, unknown))
        model.eval()
        assert torch.allclose(model.items(i), model.items(i, i))
        assert not torch.allclose(model.items(i), model.items(i, unknown))
    assert not F9["log"].item.isin(F9["FRESH"]).any()
