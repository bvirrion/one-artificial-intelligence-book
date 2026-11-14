"""lab.sae on planted dictionaries and small untrained models: codes, training, splicing,
the report and the contexts."""
import pytest
import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig
from lab.interp import run_with_patch
from lab.sae import SAE, feature_contexts, sae_report, splice, train_sae


def tiny(seed=0):
    torch.manual_seed(seed)
    m = GPT(GPTConfig(vocab_size=11, d=16, heads=2, layers=2, block_size=8))
    for p in m.parameters():
        p.data += 0.05 * torch.randn_like(p)
    return m.eval()


class Tok:
    def decode(self, ids):
        return "".join("abcdefghijk"[i] for i in ids)


def planted(n=4000, d=8, atoms=12, seed=0):
    """Each row: one or two of `atoms` unit directions, with values in [1, 2], plus an offset."""
    g = torch.Generator().manual_seed(seed)
    D = F.normalize(torch.randn(atoms, d, generator=g), dim=1)
    codes = torch.zeros(n, atoms)
    for j in range(2):
        idx = torch.randint(0, atoms, (n,), generator=g)
        on = torch.rand(n, generator=g) < (1.0 if j == 0 else 0.3)
        codes[torch.arange(n)[on], idx[on]] = 1 + torch.rand(int(on.sum()), generator=g)
    return codes @ D + 3.0, D


def test_exactly_one_kind_of_sparsity():
    with pytest.raises(ValueError):
        SAE(4, 8)
    with pytest.raises(ValueError):
        SAE(4, 8, k=2, l1=0.1)


def test_topk_keeps_at_most_k_codes_and_works_in_raw_units():
    sae = SAE(6, 20, k=3)
    with torch.no_grad():
        for p in sae.parameters():
            p.normal_()
        sae.mean.fill_(5.0)
        sae.scale.fill_(2.0)
    x = torch.randn(50, 6) + 5
    f = sae.encode(x)
    assert ((f > 0).sum(1) <= 3).all() and (f >= 0).all()
    rec, f2 = sae(x)
    assert torch.equal(f, f2)
    assert torch.allclose(rec, (f @ sae.W_dec + sae.b_dec) * 2.0 + 5.0)


def test_training_recovers_a_planted_dictionary():
    x, D = planted()
    sae = train_sae(x, 24, k=2, steps=1500, batch_size=256, lr=5e-3, seed=0)
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(24), atol=1e-5)
    cos = (D @ F.normalize(sae.W_dec.detach(), dim=1).T).max(1).values
    assert cos.min() > 0.95
    report = sae_report(sae, x)
    assert report["fvu"] < 0.05 and report["l0"] <= 2 and set(report) == {"l0", "fvu", "dead"}
    assert len(sae.history) == 16 and sae.history[0][0] == 0


def test_tied_initialisation_and_seeds():
    x, _ = planted(n=500)
    a = train_sae(x, 16, k=2, steps=1, seed=3)
    b = train_sae(x, 16, k=2, steps=1, seed=3)
    assert torch.equal(a.W_dec, b.W_dec)
    c = train_sae(x, 16, k=2, steps=1, seed=4)
    assert not torch.equal(a.W_dec, c.W_dec)
    l1 = train_sae(x, 16, l1=0.1, steps=200, batch_size=128, seed=0)
    assert l1.k is None and l1.encode(x).min() >= 0


def test_splice_puts_the_reconstruction_in_and_comes_out_cleanly():
    m = tiny()
    ids = torch.randint(0, 11, (3, 8), generator=torch.Generator().manual_seed(1))
    sae = SAE(16, 32, k=4)
    with torch.no_grad():
        for p in sae.parameters():
            p.normal_()
    clean = m(ids)
    want = run_with_patch(m, ids, {"resid.0": lambda t: sae(t)[0]})
    h = splice(m, "resid.0", sae)
    with torch.no_grad():
        got = m(ids)
    h.remove()
    assert torch.allclose(got, want) and not torch.allclose(got, clean)
    assert torch.allclose(m(ids), clean)


def test_the_report_on_a_model():
    m = tiny()
    data = torch.randint(0, 11, (400,), generator=torch.Generator().manual_seed(2))
    x = torch.randn(200, 16)
    sae = train_sae(x, 32, k=4, steps=50, batch_size=64)
    r = sae_report(sae, x, m, "resid.0", data, windows=8)
    want = (r["loss_ablated"] - r["loss_spliced"]) / (r["loss_ablated"] - r["loss_clean"])
    assert r["loss_recovered"] == pytest.approx(want)
    assert 0 <= r["dead"] <= 1 and r["l0"] <= 4


def test_contexts_by_band():
    m = tiny()
    data = torch.arange(300) % 11
    sae = SAE(16, 8, k=8)
    with torch.no_grad():
        sae.W_enc.normal_()
    top = feature_contexts(sae, m, Tok(), data, "resid.1", 0, n=5, windows=16, before=3)
    low = feature_contexts(sae, m, Tok(), data, "resid.1", 0, n=5, band="low", windows=16)
    mid = feature_contexts(sae, m, Tok(), data, "resid.1", 0, n=5, band="middle", windows=16)
    assert [v for v, _ in top] == sorted((v for v, _ in top), reverse=True)
    assert top[0][0] >= mid[0][0] >= low[0][0] > 0
    assert all(t.endswith("]") and t.count("[") == 1 and len(t) <= 6 for _, t in top)
    with pytest.raises(ValueError):
        feature_contexts(sae, m, Tok(), data, "resid.1", 0, band="best", windows=4)
