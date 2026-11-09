"""lab.base_model: the loop, its documented random order, and the cold and cached paths on a tiny tier."""
import json
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from lab.base_model import (
    BASE,
    SMALL,
    TIERS,
    TrainRecipe,
    base_model,
    base_report,
    decay_groups,
    domain_losses,
    full_loss,
    is_cached,
    recipe_lr,
    train_gpt,
)
from lab.baseline import score_ladder
from lab.corpus import Corpus, Span, batch, load_corpus
from lab.ddp import digest
from lab.gpt import GPT, GPTConfig
from lab.runcache import ROOT
from lab.schedules import warmup_cosine
from torch import nn

CFG = GPTConfig(20, 16, 2, 1, 8)
RECIPE = TrainRecipe(steps=30, batch_size=4, lr=3e-3, warmup=3, eval_every=10)


def toy_corpus():
    tokens = torch.arange(1000) % 20
    return Corpus(None, tokens[:800], tokens[800:])


def seeded(cfg=CFG, seed=1):
    torch.manual_seed(seed)
    return GPT(cfg)


def test_config_constants():
    assert (BASE.d, BASE.heads, BASE.layers, BASE.block_size, BASE.vocab_size) == (128, 4, 4, 128, 528)
    assert (SMALL.d, SMALL.heads, SMALL.layers, SMALL.block_size) == (64, 2, 2, 64)


def test_decay_covers_matrices_and_only_them():
    m = seeded()
    decayed, kept = decay_groups(m, 0.01)
    assert decayed["weight_decay"] == 0.01 and kept["weight_decay"] == 0.0
    ids = {id(p) for p in decayed["params"]}
    for name, p in m.named_parameters():
        assert (id(p) in ids) == (name.endswith(".weight") and "norm" not in name), name
    assert len(decayed["params"]) + len(kept["params"]) == len(list(m.parameters()))


def test_schedule_is_warmup_cosine():
    assert recipe_lr(RECIPE, 7) == warmup_cosine(7, 30, 3, 3e-3)


def test_loss_falls_and_history_records():
    m = seeded()
    history = train_gpt(m, toy_corpus(), TrainRecipe(steps=300, batch_size=8, lr=3e-3, warmup=10, eval_every=100))
    assert history.steps == [100, 200, 300]
    assert history.val[-1] < 0.5 < history.train[0]
    assert len(history.last) == 3


def test_log_gets_step_loss_lr_and_the_norm_before_the_clip():
    calls = []
    recipe = TrainRecipe(steps=5, batch_size=4, lr=1.0, warmup=2, clip=1e-3, eval_every=5)
    train_gpt(seeded(), toy_corpus(), recipe, lambda *a: calls.append(a))
    assert [c[0] for c in calls] == list(range(5))
    assert [c[2] for c in calls] == [recipe_lr(recipe, s) for s in range(5)]
    assert all(c[3] > 1e-2 for c in calls), "the norm logged is the one before a clip of 1e-3"


def test_the_clip_acts():
    recipe = TrainRecipe(steps=1, batch_size=4, lr=0.1, warmup=0, clip=1e-3, eval_every=1, weight_decay=0.0)
    m = seeded()
    norms = []
    train_gpt(m, toy_corpus(), recipe, lambda _s, _l, _r, n: norms.append(n))
    total = nn.utils.get_total_norm([p.grad for p in m.parameters()])
    assert total.item() == pytest.approx(1e-3, rel=1e-3) and norms[0] > 2e-3


def test_log_and_evaluation_change_nothing():
    plain = seeded()
    train_gpt(plain, toy_corpus(), TrainRecipe(steps=30, batch_size=4, lr=3e-3, warmup=3, eval_every=1000))
    logged = seeded()
    train_gpt(logged, toy_corpus(), TrainRecipe(steps=30, batch_size=4, lr=3e-3, warmup=3, eval_every=2),
              lambda *a: torch.rand(1))
    assert digest(plain) == digest(logged)


def separate_loop(cfg, corpus, recipe, extra_draw=False):
    """The documented order, written out: what Book 6 ch. 17 must be able to do."""
    torch.manual_seed(recipe.seed)
    m = GPT(cfg)
    g = torch.Generator().manual_seed(recipe.seed)
    opt = torch.optim.AdamW(decay_groups(m, recipe.weight_decay), lr=recipe.lr)
    for step in range(recipe.steps):
        for group in opt.param_groups:
            group["lr"] = recipe_lr(recipe, step)
        x, y = batch(corpus.train, cfg.block_size, recipe.batch_size, g)
        if extra_draw:
            torch.randint(2, (1,), generator=g)
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), recipe.clip)
        opt.step()
    return digest(m)


def test_a_separate_loop_reproduces_the_digest_bit_for_bit():
    corpus = toy_corpus()
    m = seeded(seed=RECIPE.seed)
    train_gpt(m, corpus, RECIPE)
    assert separate_loop(CFG, corpus, RECIPE) == digest(m)
    assert separate_loop(CFG, corpus, RECIPE, extra_draw=True) != digest(m)


def test_full_loss_covers_every_token_once():
    m = seeded()
    data = torch.randint(20, (8 * 5 + 1,))
    x, y = data[:-1].reshape(5, 8), data[1:].reshape(5, 8)
    with torch.no_grad():
        expected = F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item()
    assert full_loss(m, data, batch_size=2) == pytest.approx(expected, abs=1e-5)


def test_domain_losses_read_each_domain():
    m = seeded()
    data = torch.randint(20, (200,))
    spans = [Span("a", "a/1", "val", 0, 100), Span("b", "b/1", "val", 100, 200), Span("a", "a/2", "train", 0, 10)]
    losses = domain_losses(m, Corpus(None, data, data, spans))
    assert set(losses) == {"a", "b"}
    assert losses["a"] == pytest.approx(full_loss(m, data[:100]), abs=1e-6)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    return tmp_path


def test_cold_then_cached_on_the_tiny_tier(tiny, capfd):
    assert not is_cached("tiny")
    model, tok = base_model("tiny")
    assert is_cached("tiny")
    assert capfd.readouterr() == ("", ""), "a cold call prints nothing either"
    report = base_report("tiny")
    assert report["digest"] == digest(model) and tok.vocab_size == 528
    assert report["steps"] == 20 and report["tokens_seen"] == 20 * 8 * 16
    assert report["parameters"] == sum(p.numel() for p in model.parameters())
    assert set(report["val_by_domain"]) == {"math", "physics", "biology", "chemistry", "earth", "quant"}
    assert report["val"] < 6.3 and report["seconds"] > 0 and len(report["curve"]["steps"]) == 2
    assert report["config"]["d"] == 16 and report["recipe"]["lr"] == 2e-3
    files = sorted(p.name for p in tiny.iterdir())
    assert sum(name.endswith(".pt") for name in files) == 1 and not any(".tmp" in name for name in files)

    stamp = next(tiny.glob("*.pt")).stat().st_mtime_ns
    torch.manual_seed(5)
    state = torch.get_rng_state()
    again, _ = base_model("tiny")
    assert torch.equal(state, torch.get_rng_state()), "loading a model leaves the caller's random state alone"
    assert digest(again) == report["digest"] and next(tiny.glob("*.pt")).stat().st_mtime_ns == stamp
    assert capfd.readouterr() == ("", "")

    again.token.weight.data.zero_()
    assert digest(base_model("tiny")[0]) == report["digest"], "each call gets its own copy"
    assert all(p.requires_grad for p in again.parameters())

    code = "from lab.base_model import base_model, base_report; base_model('tiny'); base_report('tiny')"
    fresh = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert (fresh.returncode, fresh.stdout, fresh.stderr) == (0, "", "")


def test_the_key_moves_with_the_recipe(monkeypatch):
    from lab import base_model as module

    a = module._stem("tiny")
    cfg, recipe = TIERS["tiny"]
    monkeypatch.setitem(TIERS, "tiny", (cfg, TrainRecipe(steps=21, batch_size=8, lr=2e-3, warmup=2)))
    assert module._stem("tiny") != a


@pytest.mark.reference
@pytest.mark.parametrize("tier", ["small", "base"])
def test_the_cached_run_reloads_to_its_report(tier):
    model, _ = base_model(tier)
    report = base_report(tier)
    assert digest(model) == report["digest"]
    assert sum(p.numel() for p in model.parameters()) == report["parameters"]


@pytest.mark.reference
def test_the_report_holds_what_book_6_asked():
    report = base_report("small")
    assert {"digest", "val", "val_by_domain", "steps", "seconds", "tokens_seen"} <= set(report)
    json.dumps(report)


@pytest.mark.reference
def test_a_cached_load_is_silent_and_reproduces_val():
    code = "from lab.base_model import base_model, base_report; base_model(); base_report(); base_model('small')"
    fresh = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert (fresh.returncode, fresh.stdout, fresh.stderr) == (0, "", "")
    model, _ = base_model("small")
    assert full_loss(model, load_corpus().val) == pytest.approx(base_report("small")["val"], abs=1e-4)


@pytest.mark.reference
def test_the_recorded_runs():
    """The digests and scores of the runs of 2026-11-05: a change to any hashed file or pin must show here."""
    small, base = base_report("small"), base_report("base")
    assert small["digest"] == "6a5b95086912" and base["digest"] == "8a54a4405abe"
    assert small["parameters"] == 171_264 and base["parameters"] == 942_848
    assert small["val"] == pytest.approx(2.9237, abs=1e-3) and base["val"] == pytest.approx(2.5175, abs=1e-3)


@pytest.mark.reference
def test_where_the_runs_sit_on_the_ladder():
    """BASE clears every rung, back-off narrowly. SMALL does not even clear the mixtures of counts."""
    corpus = load_corpus()
    ladder = score_ladder(corpus.train, 528, val=corpus.val)
    assert base_report("base")["val"] < ladder["backoff"] < ladder["3-gram"] < base_report("small")["val"] < ladder["bigram"]
