"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version.

RMSNorm against its formula and against a mutant that centres; SwiGLU against a mutant that gates the wrong branch;
the parameter counts; tying against a copy and a transpose; the tie lost on reloading. The cached runs are `reference`.
"""
import importlib.util
import statistics
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.gpt import GPT, GPTConfig
from lab.modern import RMSNorm, SwiGLU, swiglu_hidden, tie_head
from torch import nn

HERE = Path(__file__).resolve().parents[1]
CFG = GPTConfig(vocab_size=64, d=32, heads=4, layers=2, block_size=16)


class CentringRMSNorm(RMSNorm):
    def forward(self, x):
        return super().forward(x - x.mean(dim=-1, keepdim=True))


class UpGated(SwiGLU):
    def forward(self, x):
        return self.down(self.gate(x) * F.silu(self.up(x)))


def copy_tie(model):
    model.head.weight = nn.Parameter(model.token.weight.detach().clone())
    return model


def unchecked_tie(model):
    model.head.weight = model.token.weight
    return model


def rms_is_formula(norm_class):
    torch.manual_seed(0)
    x = torch.randn(4, 16) + 3.0
    norm = norm_class(16)
    expected = x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-5)
    return torch.allclose(norm(x), expected, atol=1e-6)


@pytest.mark.parametrize("norm_class", [RMSNorm, CentringRMSNorm])
def test_rmsnorm_is_its_formula_and_a_centring_one_is_not(norm_class):
    assert rms_is_formula(norm_class) == (norm_class is RMSNorm)


def test_rmsnorm_agrees_with_layernorm_on_centred_vectors_and_has_half_the_parameters():
    torch.manual_seed(0)
    x = torch.randn(3, 8)
    x = x - x.mean(-1, keepdim=True)
    assert torch.allclose(RMSNorm(8)(x), nn.LayerNorm(8)(x), atol=1e-5)
    assert sum(p.numel() for p in RMSNorm(8).parameters()) * 2 == sum(p.numel() for p in nn.LayerNorm(8).parameters())


def gates_the_right_branch(ffn_class):
    torch.manual_seed(0)
    ffn = ffn_class(8, 12)
    x = torch.randn(5, 8)
    return torch.allclose(ffn(x), ffn.down(F.silu(ffn.gate(x)) * ffn.up(x)), atol=1e-6)


@pytest.mark.parametrize("ffn_class", [SwiGLU, UpGated])
def test_swiglu_gates_with_the_silu_branch(ffn_class):
    assert gates_the_right_branch(ffn_class) == (ffn_class is SwiGLU)


def test_the_parameter_counts():
    gelu = 64 * 256 + 256 + 256 * 64 + 64
    assert gelu == 33_088 and 3 * 64 * 256 == 49_152
    assert swiglu_hidden(64) == 171 and 3 * 64 * 171 == 32_832 and swiglu_hidden(128) == 341
    assert sum(p.numel() for p in SwiGLU(64, 171).parameters()) == 32_832
    torch.manual_seed(1)
    model = GPT(SMALL)
    before = sum(p.numel() for p in model.parameters())
    tie_head(model)
    assert (before, sum(p.numel() for p in model.parameters())) == (171_264, 137_472)


@pytest.mark.parametrize("tie", [tie_head, copy_tie])
def test_tying_shares_one_tensor_and_a_copy_does_not(tie):
    torch.manual_seed(0)
    model = tie(GPT(CFG))
    assert (model.head.weight is model.token.weight) == (tie is tie_head)


def test_tying_by_the_transpose_raises():
    model = GPT(CFG)
    with pytest.raises(TypeError, match="cannot assign"):
        model.head.weight = model.token.weight.T


@pytest.mark.parametrize("tie", [tie_head, unchecked_tie])
def test_tie_head_refuses_shapes_that_differ(tie):
    model = GPT(CFG)
    model.head = nn.Linear(CFG.d, CFG.vocab_size + 1, bias=False)
    try:
        tie(model)
        raised = False
    except ValueError:
        raised = True
    assert raised == (tie is tie_head)


@pytest.mark.parametrize("retie", [True, False])
def test_a_tied_state_stays_tied_only_if_the_tie_is_rebuilt_before_loading(retie):
    torch.manual_seed(0)
    state = tie_head(GPT(CFG)).state_dict()
    fresh = GPT(CFG)
    if retie:
        tie_head(fresh)
    fresh.load_state_dict(state)
    opt = torch.optim.AdamW(fresh.parameters(), lr=1e-2)
    x = torch.randint(CFG.vocab_size, (2, 9), generator=torch.Generator().manual_seed(0))
    F.cross_entropy(fresh(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()).backward()
    opt.step()
    assert torch.equal(fresh.head.weight, fresh.token.weight) == retie


def test_a_head_at_the_default_scale_starts_far_above_ln_vocab():
    torch.manual_seed(1)
    model = GPT(SMALL)
    nn.init.normal_(model.token.weight, std=1.0)
    tie_head(model)
    x = torch.randint(SMALL.vocab_size, (4, 65), generator=torch.Generator().manual_seed(0))
    loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()).item()
    assert loss > 5 * torch.log(torch.tensor(float(SMALL.vocab_size))).item()


def variants():
    spec = importlib.util.spec_from_file_location("variants14", HERE / "exercises" / "variants.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_variant_builds_with_its_count():
    module = variants()
    counts = {}
    for variant in module.VARIANTS:
        torch.manual_seed(1)
        counts[variant] = sum(p.numel() for p in module.build(variant, SMALL).parameters())
    assert counts == {"gpt": 171_264, "rmsnorm": 170_944, "swiglu_wide": 203_392, "swiglu": 170_752,
                      "tied": 137_472, "all": 136_640}


@pytest.mark.reference
def test_the_cached_runs():
    module = variants()
    mean = {v: statistics.mean(module.run(v, s)["val"] for s in (1, 2, 3)) for v in module.VARIANTS}
    floor = max(module.run("gpt", s)["val"] for s in (1, 2, 3)) - min(module.run("gpt", s)["val"] for s in (1, 2, 3))
    assert floor < 0.01
    assert mean["gpt"] - mean["swiglu"] > 10 * floor
    assert mean["gpt"] - mean["swiglu_wide"] > mean["gpt"] - mean["swiglu"]
    assert abs(mean["gpt"] - mean["rmsnorm"]) < floor
    assert mean["tied"] > mean["gpt"]
