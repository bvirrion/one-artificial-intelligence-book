"""Chapter 12's caches do what the prose says: a key of the block alone serves one context's keys to another, a
chained key does not and changes from the first changed block on, the leading-run cache gives the logits of the
prompt computed alone and keeps its size, a canonical rendering is one set of bytes, the time to live counts what it
should, and a restore refuses another model's state. Runs on lab.export's untrained model of BASE's shape."""
from pathlib import Path

import pytest
import torch
from lab.kv import KVCache, forward_cached
from lab.quant import quantised_copy
from lab.trace import Request

STEPS = Path(__file__).resolve().parents[1] / "steps"
LATENCY = "from lab.export import latency_model\nfrom lab.chat import load_tokenizer\n" \
          "model, tok = latency_model(), load_tokenizer()"


def load(step, stop=None):
    src = (STEPS / step).read_text(encoding="utf8").replace("model, tok = base_model()", LATENCY)
    ns: dict = {}
    exec(src[:src.index(stop)] if stop else src, ns)
    return ns


@pytest.fixture(scope="module")
def s03():
    return load("s03_unchained.py", "FIRST = ")


@pytest.fixture(scope="module")
def s13():
    return load("s13_report.py", "trace = chat_trace")


def alone(ns, ids):
    cache = KVCache(ns["model"].cfg)
    forward_cached(ns["model"], torch.tensor([ids[:-1]]), cache)
    return cache


def test_unchained_key_serves_another_context(s03):
    first, second, passage = list(range(100, 132)), list(range(200, 232)), list(range(300, 332))
    store = s03["BlockCache"](s03["key"])
    store.prefill(first + passage + [7, 8])
    cache, found = store.prefill(second + passage + [7, 8])
    truth = alone(s03, second + passage + [7, 8])
    assert found == 32
    layer0 = (cache.keys[0, :, :, 32:64] - truth.keys[0, :, :, 32:64]).abs().max()
    later = (cache.keys[1:, :, :, 32:64] - truth.keys[1:, :, :, 32:64]).abs().max()
    assert layer0 < 1e-5 and later > 1e-2


def test_chained_key_finds_only_a_shared_prefix(s13):
    first, second, passage = list(range(100, 132)), list(range(200, 232)), list(range(300, 332))
    store = s13["BlockCache"](s13["key"])
    store.prefill(first + passage + [7, 8])
    cache, found = store.prefill(second + passage + [7, 8])
    assert found == 0
    _, again = store.prefill(first + passage + [9, 9])
    assert again == 64


def test_chained_key_changes_from_the_changed_block_on(s13):
    key, ids = s13["key"], list(range(100, 164))
    for where in (0, 17, 40, 63):
        changed = ids[:where] + [7] + ids[where + 1:]
        moved = [i for i in range(4) if key(ids, i) != key(changed, i)]
        assert moved == list(range(where // 16, 4))
    assert key(ids, 2, "tenant A") != key(ids, 2, "tenant B") != key(ids, 2)


def test_leading_run_cache_matches_the_prompt_alone(s13):
    fast, system = s13["Fast"](s13["key"], 6), list(range(100, 150))
    for tail in ([1, 2, 3], [4, 5, 6, 7, 8], [1, 2, 3, 9], list(range(10, 40))):
        ids = system + tail
        cache, found = fast.prefill(ids)
        truth = alone(s13, ids)
        n = len(ids) - 1
        assert cache.position == n and torch.allclose(cache.keys[:, :, :, :n], truth.keys[:, :, :, :n], atol=1e-5)
        assert len(fast.store) <= 6
    assert found == 48  # three full blocks of the system prompt, found


def test_canonical_rendering_is_one_set_of_bytes():
    ns = load("s07_template.py", 'print("full blocks')
    tools = ns["TOOLS"]
    variants = [tools, tools[::-1], [dict(reversed(t.items())) for t in tools]]
    assert len({ns["canonical"](v) for v in variants}) == 1
    assert ns["shared"]("a" * 200, "a" * 200).split("/")[0] == ns["shared"]("a" * 200, "a" * 200).split("/")[1]


def test_time_to_live_counts_tokens_and_blocks_held():
    ns = load("s08_ttl.py", "TRACES = ")
    trace = [Request(0.0, 32, 1, prefix=(1, 2)), Request(10.0, 40, 1, prefix=(1, 2)), Request(100.0, 32, 1,
                                                                                           prefix=(1, 2))]
    found, held = ns["with_ttl"](trace, 20)
    assert found == pytest.approx(32 / 104)  # the second request finds both blocks, the third none
    assert held == pytest.approx((2 * 10 + 2 * 20 + 0) / 100 + 0.0)


def test_restore_refuses_another_models_state():
    ns = load("s12_stale.py", "save(model, SYSTEM)")
    ns["save"](ns["model"], [100, 101, 102])
    ns["restore"](ns["model"], [100, 101, 102])
    other = quantised_copy(ns["model"], 4)
    ns["restore"](other, [100, 101, 102], check=False)
    with pytest.raises(ValueError, match="KV written by model"):
        ns["restore"](other, [100, 101, 102])
