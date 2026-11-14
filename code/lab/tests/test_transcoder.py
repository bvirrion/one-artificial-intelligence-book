"""lab.transcoder on small untrained models: codes, training, replacement, the report, the
attribution graph against a written-out frozen forward, influence, pruning and interventions."""
import pytest
import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig
from lab.transcoder import (
    Graph,
    Transcoder,
    attribution_graph,
    error_share,
    influence,
    intervene,
    predicted_effect,
    prune,
    replacement,
    train_transcoder,
    transcoder_report,
)


def tiny(seed=0, layers=2):
    torch.manual_seed(seed)
    m = GPT(GPTConfig(vocab_size=11, d=16, heads=2, layers=layers, block_size=8))
    for p in m.parameters():
        p.data += 0.1 * torch.randn_like(p)
    return m.eval()


def stream(n=4000, seed=0):
    return torch.randint(0, 11, (n,), generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module")
def trained():
    model = tiny()
    tcs = {b: train_transcoder(model, b, stream(), m=32, k=4, steps=150, windows=64,
                               batch_size=256) for b in range(2)}
    return model, tcs


def test_codes_keep_k_and_decode_rescales():
    tc = Transcoder(5, 9, k=3)
    with torch.no_grad():
        tc.W_enc.normal_()
        tc.out_scale.fill_(2.0)
        tc.out_mean.fill_(1.0)
    x = torch.randn(7, 5)
    y, f = tc(x)
    assert f.shape == (7, 9) and ((f > 0).sum(1) <= 3).all() and (f >= 0).all()
    assert torch.allclose(y, (f @ tc.W_dec + tc.b_dec) * 2.0 + 1.0)


def test_training_lowers_the_error_and_keeps_unit_rows(trained):
    _, tcs = trained
    for tc in tcs.values():
        assert tc.history[-1][1] < tc.history[0][1] and not tc.training
        assert torch.allclose(tc.W_dec.norm(dim=1), torch.ones(32), atol=1e-5)
        assert tc.history[-1][2] <= 4


def test_replacement_changes_the_output_and_leaves_no_hook(trained):
    model, tcs = trained
    ids = stream(16, seed=3).view(2, 8)
    before = model(ids)
    swapped = replacement(model, tcs)(ids)
    assert swapped.shape == before.shape and not torch.allclose(swapped, before)
    assert torch.equal(model(ids), before)


def test_the_report_brackets_the_replaced_loss(trained):
    model, tcs = trained
    r = transcoder_report(model, tcs, stream(seed=4), windows=16)
    assert set(r["fvu"]) == {0, 1} and all(0 <= v for v in r["fvu"].values())
    assert r["loss_recovered"] == pytest.approx(
        (r["loss_ablated"] - r["loss_replaced"]) / (r["loss_ablated"] - r["loss_clean"]))


def frozen_reference(model, tcs, ids, token):
    """The frozen forward written out: norms' scales and attention patterns from the real
    pass, transcoder codes and errors as leaves. Returns (logit, pres, leaves)."""
    T = ids.shape[1]
    with torch.no_grad():
        x = model.token(ids) + model.position(torch.arange(T))
        std, pat, codes, errs = [], [], [], []
        for block in model.blocks:
            h = block.norm1(x)
            std.append((x.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt())
            att = block.attention
            q, k = att.split(att.query(h)), att.split(att.key(h))
            s = (q @ k.transpose(-2, -1) / att.head_d**0.5).masked_fill(
                att.future[:T, :T], float("-inf"))
            pat.append(s.softmax(-1))
            x = x + att(h)
            std.append((x.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt())
            h2 = block.norm2(x)
            out = block.feed_forward(h2)
            y, f = tcs[len(codes)](h2)
            codes.append(f)
            errs.append(out - y)
            x = x + out
        final_std = (x.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
    emb = (model.token(ids) + model.position(torch.arange(T))).detach().requires_grad_(True)
    codes = [c.clone().requires_grad_(True) for c in codes]
    errs = [e.clone().requires_grad_(True) for e in errs]

    def norm(n, x, s):
        return (x - x.mean(-1, keepdim=True)) / s * n.weight + n.bias

    x, pres = emb, []
    for b, block in enumerate(model.blocks):
        att = block.attention
        h = norm(block.norm1, x, std[2 * b])
        mixed = pat[b] @ att.split(att.value(h))
        x = x + att.out(mixed.transpose(1, 2).reshape(1, T, -1))
        h2 = norm(block.norm2, x, std[2 * b + 1])
        pres.append(tcs[b].pre(h2))
        x = x + tcs[b].decode(codes[b]) + errs[b]
    logit = model.head(norm(model.norm, x, final_std))[0, -1, token]
    return logit, pres, (emb, codes, errs)


def test_the_graph_is_the_frozen_forward_and_is_exact_at_the_input(trained):
    model, tcs = trained
    ids = stream(8, seed=5).view(1, 8)
    token = 3
    g = attribution_graph(model, tcs, ids, token)
    logit, pres, (emb, codes, errs) = frozen_reference(model, tcs, ids, token)
    with torch.no_grad():
        real = model(ids)[0, -1, token]
    assert logit.item() == pytest.approx(real.item(), abs=1e-4)
    t = g.target
    assert (g.A[t].sum() + g.bias[t]).item() == pytest.approx(real.item(), abs=1e-4)
    ge, gc, gr = torch.autograd.grad(logit, [emb, codes[0], errs[1]], retain_graph=True)
    for p in range(8):
        i = g.index(("embed", -1, p, int(ids[0, p])))
        assert g.J[t, i].item() == pytest.approx((ge[0, p] @ emb[0, p]).item(), abs=1e-4)
        i = g.index(("error", 1, p, -1))
        assert g.J[t, i].item() == pytest.approx((gr[0, p] @ errs[1][0, p]).item(), abs=1e-4)
    for i, (kind, b, p, j) in enumerate(g.nodes):
        if kind == "feature" and b == 0:
            assert g.J[t, i].item() == pytest.approx(gc[0, p, j].item(), abs=1e-4)
            assert g.values[i].item() == pytest.approx(codes[0][0, p, j].item())
    # a block-1 feature's row: its pre-activation's gradient
    row = next(i for i, n in enumerate(g.nodes) if n[0] == "feature" and n[1] == 1)
    _, b, p, j = g.nodes[row]
    (gc0,) = torch.autograd.grad(pres[1][0, p, j], [codes[0]])
    for i, (kind, bb, pp, jj) in enumerate(g.nodes):
        if kind == "feature" and bb == 0:
            assert g.J[row, i].item() == pytest.approx(gc0[0, pp, jj].item(), abs=1e-4)
        if kind == "feature" and bb == 1:
            assert g.J[row, i] == 0


def test_influence_on_a_chain():
    nodes = [("embed", -1, 0, 0), ("feature", 0, 0, 0), ("logit", 1, 0, 0)]
    A = torch.tensor([[0.0, 0, 0], [2.0, 0, 0], [1.0, 3.0, 0]])
    g = Graph(nodes, torch.ones(3), A, A, torch.zeros(3), 2, [0])
    inf = influence(g)
    # W: feature <- embed 1; logit <- embed 0.25, feature 0.75; embed's paths: 0.25 + 0.75 * 1
    assert inf[1].item() == pytest.approx(0.75) and inf[0].item() == pytest.approx(1.0)
    assert error_share(g) == 0.0


def test_prune_keeps_the_most_influential_features(trained):
    model, tcs = trained
    g = attribution_graph(model, tcs, stream(8, seed=6).view(1, 8), 2)
    small = prune(g, keep=0.5)
    feats = sum(n[0] == "feature" for n in g.nodes)
    assert 0 < small.meta["features"] <= feats and small.meta["kept"] >= 0.5
    assert small.nodes[small.target][0] == "logit"
    assert sum(n[0] != "feature" for n in small.nodes) == sum(n[0] != "feature" for n in g.nodes)
    assert 0.0 <= error_share(g) <= 1.0


def test_interventions(trained):
    model, tcs = trained
    ids = stream(8, seed=7).view(1, 8)
    g = attribution_graph(model, tcs, ids, 5)
    i = next(i for i, n in enumerate(g.nodes) if n[0] == "feature" and n[1] == 0)
    _, b, p, j = g.nodes[i]
    v = g.values[i].item()
    with torch.no_grad():
        clean = model(ids)
    assert torch.allclose(intervene(model, tcs, ids, {(b, p, j): v}), clean, atol=1e-5)
    assert predicted_effect(g, {(b, p, j): v}) == pytest.approx(0.0, abs=1e-6)
    one, two = (predicted_effect(g, {(b, p, j): v + s}) for s in (1.0, 2.0))
    assert two == pytest.approx(2 * one, rel=1e-4, abs=1e-6)
    moved = intervene(model, tcs, ids, {(b, p, j): v + 1.0})
    assert not torch.allclose(moved, clean)
    assert torch.equal(model(ids), clean)
    assert F.softmax(moved[0, -1], -1).sum().item() == pytest.approx(1.0)
