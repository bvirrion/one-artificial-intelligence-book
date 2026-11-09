"""What chapter 2 claims, on an untrained model of the base model's shape: this is what CI checks."""
import importlib.util
from pathlib import Path

import pytest
import torch
from lab.base_model import BASE
from lab.gpt import GPT
from lab.kv import KVCache, forward_cached
from lab.sampling import generate

STEPS = Path(__file__).resolve().parents[1] / "steps"
DROP = ("model, tok = base_model()", 'val = load_corpus("base").val',
        'text = torch.tensor([tok.encode("The old house stood at the end of the lane. " * 20)])',
        "seqs = torch.stack([val[i * 20_000:i * 20_000 + 2 * T] for i in range(16)])")


def load(step, cut, **given):
    """The step's definitions, up to `cut`, with the cached model and the corpus replaced by `given`."""
    src = (STEPS / step).read_text(encoding="utf8").split(cut)[0]
    for line in DROP:
        src = src.replace(line, "")
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    module.__dict__.update(given)
    exec(src, module.__dict__)
    return module


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(BASE).eval()


@pytest.fixture(scope="module")
def text():
    return torch.randint(512, (1, 128), generator=torch.Generator().manual_seed(3))


def cached_vs_full(step, model, text):
    m = load(step, "\nwindows =", model=model)
    with torch.no_grad():
        return (m.cached_logits(model, text) - model(text)).abs().max().item()


def test_the_cached_path_matches_the_plain_one(model, text):
    assert cached_vs_full("s05_equal.py", model, text) < 1e-4


def test_the_position_off_by_one_fails_the_comparison(model, text):
    assert cached_vs_full("s06_position_bug.py", model, text) > 1e-2


def test_the_wrong_mask_slice_crashes_at_the_first_cached_step(model, text):
    m = load("s07_mask_slice.py", "\nwindows =", model=model)
    cache = []
    m.step(model, text[:, :16], cache)
    with pytest.raises(RuntimeError, match="is invalid for input of size"):
        m.step(model, text[:, 16:17], cache)


def test_the_preallocated_cache_agrees_with_lab_kv(model, text):
    m = load("s09_preallocate.py", "\n\ndef ms_per_token", model=model)
    a, b = m.KVCache(model.cfg), KVCache(model.cfg)
    assert torch.equal(m.forward_cached(model, text[:, :20], a), forward_cached(model, text[:, :20], b))
    assert torch.equal(m.forward_cached(model, text[:, 20:21], a), forward_cached(model, text[:, 20:21], b))
    assert a.bytes() == 524_288


@pytest.mark.parametrize("settings", [{"temperature": 0}, {"temperature": 1.0}, {"temperature": 0.8, "top_k": 20}])
def test_the_cached_sampler_draws_what_generate_draws(model, text, settings):
    m = load("s10_generate.py", "\n\nprompt =", model=model)
    a = generate(model, text[:, :16].expand(2, -1), 40, seed=7, **settings)
    assert torch.equal(a, m.generate_cached(model, text[:, :16].expand(2, -1), 40, seed=7, banned=(), **settings))


def test_the_block_end_strategies_cost_what_the_chapter_says(model):
    seqs = torch.randint(512, (2, 256), generator=torch.Generator().manual_seed(4))
    m = load("s12_drop_oldest.py", "\ntargets =", model=model, T=128, seqs=seqs)
    full, crop_work = m.crop(seqs)
    chunk, chunk_work = m.chunked(seqs)
    slid, _ = m.slide(seqs)
    assert (crop_work, chunk_work) == (16_384, 639)
    assert (chunk[:, 0] - full[:, 0]).abs().max() < 1e-4  # the first prediction is the same full block
    assert (slid[:, 5] - full[:, 5]).abs().max() > 1e-2  # sliding gives other logits than cropping


def test_the_counts_of_recomputed_keys():
    m = load("s01_waste.py", "\n\nprint(")
    assert m.kv_vectors(16, 100, 4) == (26_200, 460)


def test_the_bytes_per_token():
    m = load("s13_memory.py", "\n\nprint(")
    assert m.kv_bytes(BASE, 1, 1) == 4_096 and m.kv_bytes(BASE, 1, 1, kv_heads=1) == 1_024
