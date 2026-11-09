"""What the chapter claims, and each check rejecting a broken version: the window and sparse designs equal dense
attention under their masks; full, window, sparse and compressed are causal and Linformer is not; a summary or a
cell readable by all (mutants) breaks causality; the needle windows hold the needle, the question and the answer where
the record says; needle_loss weighs the code as much as the window; retarget at scale 1 is the trained model; learned
positions stop at their table. The cached runs are `reference`."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from lab import checks
from lab.corpus import load_corpus
from lab.modern import rotary
from lab.needle import SYMBOLS, make_needle_docs, needle_loss, sentence

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from longctx import DESIGNS, BlockLocal, allowed, build, retarget  # noqa: E402


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def dense(att, x, mask):
    """Attention with every score computed and the mask applied: the reference for the block computation."""
    B, T, d = x.shape
    h, dh = att.heads, att.head_d
    q = rotary(att.query(x).view(B, T, h, dh).transpose(1, 2))
    k = rotary(att.key(x).view(B, T, h, dh).transpose(1, 2))
    v = att.value(x).view(B, T, h, dh).transpose(1, 2)
    s = (q @ k.transpose(-2, -1) / dh**0.5).masked_fill(~mask, float("-inf"))
    return att.out((s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d))


@pytest.mark.parametrize("design", ["window", "sparse"])
def test_block_computation_equals_the_dense_mask(design):
    torch.manual_seed(0)
    att = build(design, 128, w=32, c=4).blocks[0].attention
    x = torch.randn(2, 128, 64)
    assert (att(x) - dense(att, x, allowed(design, 128, w=32, c=4))).abs().max() < 1e-5


def test_full_mask_is_causal_and_window_reads_w():
    ok = allowed("window", 256)
    assert ok.sum(1).max() == 64 and not ok.triu(1).any()
    sparse = allowed("sparse", 512)
    assert sparse[-1].sum() == 120 and round(sparse.sum().item() / 512, 1) == 81.6


@pytest.mark.parametrize("design", list(DESIGNS) + ["linformer"])
def test_causality(design):
    torch.manual_seed(1)
    model = build(design, 128)
    if design == "linformer":
        with pytest.raises(AssertionError):
            checks.assert_causal(model, 528, length=128)
    else:
        checks.assert_causal(model, 528, length=128)


class EarlySummary(BlockLocal):
    """Mutant: a block's summary readable from the block's first position, before the block has ended."""

    def extra(self, k, v):
        ke, ve, last = super().extra(k, v)
        return ke, ve, last - (self.w - 1)


class EveryCell(BlockLocal):
    """Mutant: every sparse cell readable by every query, as a cell that is global in both directions."""

    def extra(self, k, v):
        ke, ve, last = super().extra(k, v)
        return ke, ve, last - 10**6


@pytest.mark.parametrize("mutant,design", [(EarlySummary, "compressed"), (EveryCell, "sparse")])
def test_mutants_leak(mutant, design):
    torch.manual_seed(1)
    model = build(design, 128)
    for block in model.blocks:
        good = block.attention
        block.attention = mutant(model.cfg, design)
        block.attention.load_state_dict(good.state_dict())
    with pytest.raises(AssertionError):
        checks.assert_causal(model, 528, length=128)


def test_needle_windows(corpus):
    tok = corpus.tok
    docs = make_needle_docs(corpus, 128, 50, seed=3)
    size = len(sentence(tok, 0))
    assert size == 9 and all(len(tok.encode(s)) == 1 for s in SYMBOLS)
    for i in range(50):
        w = docs.where[i].item()
        assert docs.x[i, w : w + size - 2].tolist() == sentence(tok)
        assert docs.x[i, w + size - 2] == docs.answers[i] == docs.y[i, -2]
        assert docs.x[i, -(size - 1) :].tolist() == sentence(tok) + [docs.answers[i].item()]
        assert docs.back[i] == 126 - (w + size - 2)
    deep = make_needle_docs(corpus, 128, 4, seed=3, depth=0.0)
    assert (deep.where == 0).all()
    with pytest.raises(ValueError):
        make_needle_docs(corpus, 16, 4, seed=3)


def test_needle_loss_weighs_the_code(corpus):
    docs = make_needle_docs(corpus, 64, 8, seed=4)
    logits = torch.zeros(8, 64, 528)
    window = F.cross_entropy(logits.flatten(0, 1), docs.y.flatten())
    assert abs(needle_loss(logits, docs) - 2 * window) < 1e-5  # uniform logits: both terms ln 528


def test_retarget_at_scale_one_is_the_model():
    torch.manual_seed(2)
    model = build("full", 64)
    same = retarget(model, 64, 1.0)
    x = torch.randint(528, (2, 64))
    assert (model(x) - same(x)).abs().max() < 1e-5
    assert (model(x) - retarget(model, 64, 0.5)(x)).abs().max() > 1e-3


def test_learned_positions_stop_at_their_table():
    from lab.modern import ModernConfig, ModernGPT

    model = ModernGPT(ModernConfig(528, 16, 2, 1, 32))
    model(torch.zeros(1, 32, dtype=torch.long))
    with pytest.raises(IndexError):
        model(torch.zeros(1, 33, dtype=torch.long))


@pytest.mark.reference
def test_cached_runs():
    from harness import long, recall_by_back, short

    assert short()["curve"][-1][1] == 1.0
    assert recall_by_back(long("full")) == [1.0, 1.0, 1.0, 1.0]
    for design in ("window", "sparse", "compressed"):
        bands = recall_by_back(long(design))
        assert bands[0] == 1.0 and max(bands[2:]) < 0.4
