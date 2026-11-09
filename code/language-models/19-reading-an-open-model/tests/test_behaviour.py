"""What the chapter claims, and each check rejecting a broken version: the count against a build of the same
decisions for all three families, the published totals, the strict reader against a lenient one, causality of the
small builds, the masks in a checkpoint, the rounding rule, and the index's name patterns against a renaming in the
wrong order. Nothing here downloads anything: the configs are transcribed in exercises/release.py."""
import collections
import dataclasses
import re
import runpy
import sys
from pathlib import Path

import pytest
import torch
from lab import checks
from lab.accounting import parameters
from lab.gpt import GPTConfig

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from release import (  # noqa: E402
    CONFIGS,
    GPT2,
    GPT2_HPARAMS,
    OLMOE,
    OLMOE_INDEX,
    PUBLISHED,
    TINYLLAMA,
    Attention,
    OpenModel,
    active,
    count,
    numel,
    on_meta,
    read,
    rotate,
    saved,
)

SMALL = {
    "gpt2": dict(vocab=40, d=16, layers=2, heads=4, kv_heads=4, ff=64, context=12),
    "tinyllama": dict(vocab=40, d=16, layers=2, heads=4, kv_heads=2, ff=24, context=12),
    "olmoe": dict(vocab=40, d=16, layers=2, heads=4, kv_heads=4, ff=8, context=12, experts=4, top_k=2),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_formula_equals_the_build(name):
    a = read(CONFIGS[name])
    assert count(a)["total"] == numel(on_meta(a))
    small = dataclasses.replace(a, **SMALL[name])
    assert count(small)["total"] == numel(OpenModel(small))


def test_published_totals_to_the_digit():
    gpt2, tl, ol = read(GPT2), read(TINYLLAMA), read(OLMOE)
    assert saved(on_meta(gpt2, keep_mask=True)) == PUBLISHED["gpt2"]["hub_file"]
    assert count(gpt2)["total"] == 124_439_808 != PUBLISHED["gpt2"]["hub_file"]
    assert count(tl)["total"] == PUBLISHED["tinyllama"]["hub_file"]
    assert count(ol)["total"] == PUBLISHED["olmoe"]["hub_file"] == PUBLISHED["olmoe"]["index_bytes"] // 2
    assert active(ol) == 1_282_017_280


def test_the_lab_formula_is_not_gpt2s():
    """The mutant: chapter 12's formula, untied and without attention biases, misses GPT-2 by 25,977,600."""
    c = GPT2
    lab = parameters(GPTConfig(c["vocab_size"], c["n_embd"], c["n_head"], c["n_layer"], c["n_positions"]))
    assert lab["total"] - count(read(GPT2))["total"] == 38_597_376 - 36_864


def test_strict_reader_rejects_unknown_and_missing_keys():
    with pytest.raises(KeyError, match="n_vocab"):
        read(GPT2_HPARAMS, "gpt2")
    renamed = {("n_kv_heads" if k == "num_key_value_heads" else k): v for k, v in TINYLLAMA.items()}
    with pytest.raises(KeyError, match="n_kv_heads"):
        read(renamed)
    missing = {k: v for k, v in TINYLLAMA.items() if k != "num_key_value_heads"}
    with pytest.raises(KeyError):
        read(missing)


def test_lenient_reader_is_silently_wrong():
    step = runpy.run_path(str(HERE / "steps" / "s10_fails.py"))
    renamed = step["renamed"]
    assert count(step["lenient"](TINYLLAMA))["total"] == PUBLISHED["tinyllama"]["hub_file"]
    assert count(step["lenient"](renamed))["total"] - PUBLISHED["tinyllama"]["hub_file"] == 161_480_704


@pytest.mark.parametrize("name", list(CONFIGS))
def test_small_builds_are_causal(name):
    torch.manual_seed(0)
    small = dataclasses.replace(read(CONFIGS[name]), **SMALL[name])
    checks.assert_causal(OpenModel(small), small.vocab, length=12)


def test_a_model_without_the_mask_is_caught():
    class Unmasked(Attention):
        def forward(self, x):
            self.mask.fill_(True)
            return super().forward(x)

    torch.manual_seed(0)
    small = dataclasses.replace(read(TINYLLAMA), **SMALL["tinyllama"])
    model = OpenModel(small)
    for block in model.blocks:
        block.attention.__class__ = Unmasked
    with pytest.raises(AssertionError):
        checks.assert_causal(model, small.vocab, length=12)


def test_rotary_scores_depend_on_offset_only():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    qs, ks = rotate(q.expand(1, 1, 10, 8)), rotate(k.expand(1, 1, 10, 8))
    s = (qs @ ks.transpose(-2, -1))[0, 0]
    assert torch.allclose(s[5, 2], s[7, 4], atol=1e-5) and not torch.allclose(s[5, 2], s[5, 4], atol=1e-3)
    assert torch.allclose(qs.norm(dim=-1), q.norm(dim=-1).expand(1, 1, 10), atol=1e-5)


def test_tied_head_is_counted_once_and_masks_are_not_parameters():
    a = dataclasses.replace(read(GPT2), **SMALL["gpt2"])
    model = OpenModel(a)
    assert model.head.weight is model.token.weight and saved(model) == numel(model)
    kept = OpenModel(a, keep_mask=True)
    assert saved(kept) - numel(kept) == a.layers * a.context**2
    untied = OpenModel(dataclasses.replace(a, tied=False))
    assert numel(untied) - numel(model) == a.vocab * a.d


def test_rounding_rule():
    step = runpy.run_path(str(HERE / "steps" / "s06_rounding.py"))
    assert step["rounded_up"](2048, 256) == 5632 == TINYLLAMA["intermediate_size"]
    assert step["rounded_up"](2048, 1) == 5461 and step["ours"] == 5461


def test_index_patterns_catch_a_renaming_in_the_wrong_order():
    step = runpy.run_path(str(HERE / "steps" / "s08_weight_index.py"))
    names = list(on_meta(read(OLMOE)).state_dict())
    rename = step["RENAME"]
    experts = next(r for r in rename if "experts" in r[0])
    wrong = [(r"\.(gate|up|down)\.", r".\1_proj.") if r is experts else r for r in rename]  # after the router

    def patterns(rules):
        out = collections.Counter()
        for name in names:
            for pattern, new in rules:
                name = re.sub(pattern, new, name)
            out[re.sub(r"\.\d+\.", ".N.", name)] += 1
        return dict(out)

    assert patterns(rename) == OLMOE_INDEX
    bad = patterns(wrong)
    assert sum(bad.values()) == sum(OLMOE_INDEX.values()) and bad != OLMOE_INDEX
