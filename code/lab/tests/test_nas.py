"""lab.nas: the grid, the parameter formula, the budget rule and the cache, without training anything long."""
import json

import pytest
from lab import nas
from lab.gpt import GPT, GPTConfig


def test_count_params_matches_the_model():
    for cfg in (GPTConfig(528, 64, 2, 1, 64, 2), GPTConfig(528, 96, 4, 3, 64, 4), GPTConfig(528, 128, 4, 4, 128)):
        assert nas.count_params(cfg) == sum(p.numel() for p in GPT(cfg).parameters())
    assert nas.count_params(GPTConfig(528, 128, 4, 4, 128)) == 942_848


def test_space_respects_the_cap():
    cfgs = nas.space()
    assert len(cfgs) == 42 and all(nas.count_params(c) <= nas.CAP for c in cfgs)
    assert len(nas.space(cap=10**9)) == 48 and all(c.block_size == 64 for c in cfgs)


def test_equal_budget_means_fewer_steps_for_more_parameters():
    small, large = GPTConfig(528, 64, 2, 1, 64, 2), GPTConfig(528, 128, 4, 2, 64, 4)
    assert nas.steps_for(small, 1.0) > nas.steps_for(large, 1.0)
    for cfg in (small, large):
        used = 6 * nas.count_params(cfg) * nas.BATCH * nas.BLOCK * nas.steps_for(cfg, 1.0)
        assert abs(used / nas.UNIT - 1) < 0.01


def test_flops_grow_with_context_only_through_attention():
    cfg = GPTConfig(528, 64, 2, 2, 64, 4)
    assert nas.flops_per_token(cfg, 32) - nas.flops_per_token(cfg, 0) == 2 * 2 * 2 * 32 * 64


def test_trained_reads_the_cache_without_training(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    cfg = nas.space()[0]
    key = nas._key(cfg, 0.5, 3)
    (tmp_path / f"{key}.json").write_text(json.dumps({"loss": 4.0, "steps": 1, "params": 2}), encoding="utf8")
    assert nas.trained([cfg], budget=0.5, seed=3) == [{"loss": 4.0, "steps": 1, "params": 2}]
    assert nas._key(cfg, 0.5, 4) != key and nas._key(cfg, 1.0, 3) != key


def test_training_is_deterministic(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    pytest.importorskip("lab.corpus")
    from lab.corpus import load_corpus

    corpus = load_corpus("base")
    cfg = GPTConfig(528, 64, 2, 1, 64, 2)
    a, b = nas.train_one(cfg, 0.01, 1, corpus), nas.train_one(cfg, 0.01, 1, corpus)
    assert a == b and a["steps"] == nas.steps_for(cfg, 0.01) and 5.0 < a["loss"] < 6.5
