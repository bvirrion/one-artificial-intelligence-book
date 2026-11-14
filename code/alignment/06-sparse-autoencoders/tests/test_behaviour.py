"""What chapter 6 relies on, checked fast: the ground-truth measures on dictionaries whose answer
is known, the cache key of a dictionary, and the shrinkage of the L1 optimum. The claims about
trained dictionaries are `reference` tests."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from lab.sae import SAE

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
import dictionary  # noqa: E402
from truth import recovery, shrinkage  # noqa: E402


def exact_sae(d):
    """An SAE that rebuilds any x exactly: codes relu(x) and relu(-x), rows e_i and -e_i."""
    sae = SAE(d, 2 * d, k=2 * d)
    eye = torch.eye(d)
    with torch.no_grad():
        sae.W_enc.copy_(torch.cat([eye, -eye], 1))
        sae.W_dec.copy_(torch.cat([eye, -eye], 0))
    return sae


def test_an_exact_dictionary_has_no_shrinkage():
    W = F.normalize(torch.randn(5, 20, generator=torch.Generator().manual_seed(0)), dim=0)
    x = torch.zeros(300, 20)
    x[torch.arange(300), torch.arange(300) % 20] = torch.rand(300) + 0.1  # one feature on
    h = x @ W.T
    assert abs(shrinkage(exact_sae(5), h, x, W) - 1.0) < 1e-5


def test_a_dictionary_that_halves_reads_a_shrinkage_of_one_half():
    sae = exact_sae(5)
    with torch.no_grad():
        sae.W_dec.mul_(0.5)
    W = F.normalize(torch.randn(5, 20, generator=torch.Generator().manual_seed(1)), dim=0)
    x = torch.zeros(100, 20)
    x[torch.arange(100), torch.arange(100) % 20] = 1.0
    assert abs(shrinkage(sae, x @ W.T, x, W) - 0.5) < 1e-5


def test_recovery_finds_the_stored_columns_and_ignores_the_dropped_ones():
    W = F.normalize(torch.randn(5, 8, generator=torch.Generator().manual_seed(2)), dim=0)
    W[:, 6:] *= 0.01  # two features not stored
    sae = SAE(5, 10, k=1)
    with torch.no_grad():
        sae.W_dec.copy_(torch.cat([F.normalize(W[:, :6].T, dim=1), torch.eye(5)[:4]]))
    cos = recovery(sae, W)
    assert cos.shape == (6,) and torch.allclose(cos, torch.ones(6), atol=1e-5)


def test_the_l1_optimum_is_the_soft_threshold():
    a, lam = 0.8, 0.3
    f = torch.linspace(0, 1, 100_001)
    best = f[((a - f) ** 2 + lam * f).argmin()].item()
    assert abs(best - (a - lam / 2)) < 1e-4


def test_each_setting_has_its_own_cache_entry():
    one = dictionary._stem({"m": 1024, "k": 16, "l1": None, "tied": True, "steps": 3000})
    two = dictionary._stem({"m": 1024, "k": 16, "l1": None, "tied": False, "steps": 3000})
    assert one.startswith("aln-sae-1024-") and one != two
    assert one == dictionary._stem({"steps": 3000, "tied": True, "l1": None, "k": 16, "m": 1024})


@pytest.mark.reference
def test_the_labels_follow_the_windows_collect_draws():
    from lab.base_model import base_model
    from lab.corpus import load_corpus
    from labels import labels

    _, tok = base_model("base")
    x, ids = dictionary.activations("val", windows=40, seed=5)
    quant, formula = labels(tok, ids, "val", 40, 5)
    assert x.shape == (40 * 128, 128) and quant.shape == formula.shape == (40 * 128,)
    val = load_corpus("base").val
    g, starts = torch.Generator().manual_seed(5), []
    for left in range(40, 0, -16):
        starts.append(torch.randint(len(val) - 129, (min(16, left),), generator=g))
    first = torch.cat(starts)
    assert torch.equal(val[first[:, None] + torch.arange(128)], ids)
    assert 0 < formula.float().mean() < 0.5


@pytest.mark.reference
def test_the_toy_hidden_vectors_have_seventeen_stored_features():
    from truth import toy_hidden

    h, x, W = toy_hidden(samples=1000)
    assert h.shape == (1000, 5) and x.shape == (1000, 20) and W.shape == (5, 20)
    assert int((W.norm(dim=0) > 0.5).sum()) == 17
    assert torch.allclose(h, x @ W.T)
