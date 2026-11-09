"""lab.kv: the cached path agrees with the model it caches, and generate_cached with lab.sampling.generate."""
import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.kv import SPECIALS, KVCache, forward_cached, generate_cached
from lab.sampling import generate

CFG = GPTConfig(528, 32, 4, 2, 40)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_cached_logits_match_the_full_forward(model):
    ids = torch.randint(512, (2, 40), generator=torch.Generator().manual_seed(1))
    cache = KVCache(CFG, batch_size=2)
    parts = [forward_cached(model, ids[:, :13], cache)] + [forward_cached(model, ids[:, t:t + 1], cache)
                                                          for t in range(13, 40)]
    with torch.no_grad():
        full = model(ids)
    assert (torch.cat(parts, dim=1) - full).abs().max() < 1e-5
    assert cache.position == 40 and cache.bytes() == 2 * 2 * 2 * 4 * 40 * 8 * 4


@pytest.mark.parametrize("temperature,top_k", [(0, None), (1.0, None), (0.8, 20)])
def test_generate_cached_writes_what_generate_writes(model, temperature, top_k):
    ids = torch.randint(512, (3, 7), generator=torch.Generator().manual_seed(2))
    a = generate(model, ids, 30, temperature=temperature, top_k=top_k, seed=5)
    b = generate_cached(model, ids, 30, temperature=temperature, top_k=top_k, seed=5, banned=())
    assert torch.equal(a, b)


def test_banned_ids_are_never_written(model):
    out = generate_cached(model, torch.zeros(4, 3, dtype=torch.long), 30, temperature=2.0)
    assert not torch.isin(out[:, 3:], torch.tensor(SPECIALS)).any()


def test_the_block_end_is_refused_before_any_work(model):
    with pytest.raises(ValueError, match="block size 40"):
        generate_cached(model, torch.zeros(1, 30, dtype=torch.long), 11)
    cache = KVCache(CFG)
    forward_cached(model, torch.zeros(1, 40, dtype=torch.long), cache)
    with pytest.raises(ValueError, match="40 cached"):
        forward_cached(model, torch.zeros(1, 1, dtype=torch.long), cache)
