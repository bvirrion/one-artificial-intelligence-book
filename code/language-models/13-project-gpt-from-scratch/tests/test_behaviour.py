"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version.

The seven tests of lab.invariants and lab.checks, each against the lab's GPT and against the mutant it exists to catch,
on a small configuration so that CI runs them in seconds. The cached runs are `reference`.
"""
import json
import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from lab import checks, invariants
from lab.ddp import digest
from lab.gpt import GPT, GPTConfig

CFG = GPTConfig(vocab_size=64, d=32, heads=4, layers=2, block_size=16)


class OneBlockSeesAhead(GPT):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks[1].attention.future.zero_()


class LoudHead(GPT):
    def __init__(self, cfg):
        super().__init__(cfg)
        torch.nn.init.normal_(self.head.weight, std=1.0)


class TokenBlind(GPT):
    def features(self, ids):
        x = self.position(torch.arange(ids.shape[1])).expand(len(ids), -1, -1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class ClampedPositions(GPT):
    def __init__(self, cfg):
        super().__init__(cfg)
        for block in self.blocks:
            block.attention.future = torch.ones(2 * cfg.block_size, 2 * cfg.block_size).triu(1).bool()

    def features(self, ids):
        x = self.token(ids) + self.position(torch.arange(ids.shape[1]).clamp(max=self.cfg.block_size - 1))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class ListedBlocks(GPT):
    def __init__(self, cfg):
        super().__init__(cfg)
        blocks = list(self.blocks)
        del self.blocks
        self.blocks = blocks


def fresh(model_class=GPT):
    torch.manual_seed(0)
    return model_class(CFG)


def train(model, tokens, shift=1, steps=200, T=16):
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        starts = torch.randint(len(tokens) - T - shift, (16,), generator=g).tolist()
        x = torch.stack([tokens[s : s + T] for s in starts])
        y = torch.stack([tokens[s + shift : s + shift + T] for s in starts])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()


def fails(check):
    try:
        check()
    except AssertionError:
        return True
    return False


@pytest.mark.parametrize("model_class", [GPT, OneBlockSeesAhead])
def test_causality_catches_one_block_that_sees_ahead(model_class):
    assert fails(lambda: checks.assert_causal(fresh(model_class), CFG.vocab_size, length=16)) == (model_class != GPT)


@pytest.mark.parametrize("model_class", [GPT, LoudHead])
def test_first_loss_catches_a_loud_head(model_class):
    assert fails(lambda: invariants.assert_first_loss(fresh(model_class), CFG.vocab_size)) == (model_class != GPT)


@pytest.mark.parametrize("shift", [1, 0])
def test_the_shift_test_catches_unshifted_targets(shift):
    assert fails(lambda: invariants.assert_shifted(lambda m, t: train(m, t, shift=shift))) == (shift == 0)


@pytest.mark.parametrize("model_class", [GPT, TokenBlind])
def test_one_batch_catches_a_token_blind_model(model_class):
    x, y = torch.randint(CFG.vocab_size, (2, 4, 16), generator=torch.Generator().manual_seed(2))
    assert fails(lambda: invariants.assert_overfits_batch(fresh(model_class), x, y)) == (model_class != GPT)


@pytest.mark.parametrize("model_class", [GPT, ClampedPositions])
def test_the_block_limit_catches_clamped_positions(model_class):
    assert fails(lambda: invariants.assert_block_limit(fresh(model_class))) == (model_class != GPT)


@pytest.mark.parametrize("model_class", [GPT, ListedBlocks])
def test_the_count_catches_blocks_in_a_python_list(model_class):
    assert fails(lambda: invariants.assert_parameter_count(fresh(model_class))) == (model_class != GPT)


def test_listed_blocks_never_train():
    model = fresh(ListedBlocks)
    before = model.blocks[0].feed_forward[0].weight.clone()
    train(model, torch.randint(CFG.vocab_size, (500,), generator=torch.Generator().manual_seed(1)), steps=5)
    assert torch.equal(before, model.blocks[0].feed_forward[0].weight)
    assert sum(p.numel() for p in model.parameters()) < sum(p.numel() for p in fresh().parameters())


@pytest.mark.parametrize("seeded", [True, False])
def test_repeatability_catches_an_unseeded_run(seeded):
    def run():
        if seeded:
            torch.manual_seed(0)
        model = GPT(CFG)
        train(model, torch.randint(CFG.vocab_size, (500,), generator=torch.Generator().manual_seed(1)), steps=5)
        return digest(model)

    assert fails(lambda: invariants.assert_deterministic(run)) == (not seeded)


def test_a_changed_block_size_cannot_load_even_without_strict():
    longer = GPT(replace(CFG, block_size=32))
    for strict in (True, False):
        with pytest.raises(RuntimeError, match="size mismatch for position.weight"):
            longer.load_state_dict(fresh().state_dict(), strict=strict)


def test_one_thread_twice_gives_one_digest():
    digests = []
    for _ in range(2):
        model = fresh()
        train(model, torch.randint(CFG.vocab_size, (500,), generator=torch.Generator().manual_seed(1)), steps=5)
        digests.append(digest(model))
    assert digests[0] == digests[1]


@pytest.mark.reference
def test_seed_one_reproduces_the_cached_small_run_and_the_seeds_spread_little():
    from lab.base_model import base_report
    from lab.runcache import cache_dir

    runs = [json.loads(p.read_text()) for p in sorted(cache_dir().glob("lm13-small-seed*.json"))]
    assert len(runs) >= 5
    assert any(r["seed"] == 1 and r["digest"] == base_report("small")["digest"] for r in runs)
    vals = [r["val"] for r in runs]
    mean = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
    assert sd < 0.01 and min(vals) > 2.904


@pytest.mark.reference
def test_base_beats_backoff_and_small_does_not():
    from lab.base_model import base_report

    assert 0.04 < 2.5659 - base_report("base")["val"] < 0.06
    assert base_report("small")["val"] > 2.9036
