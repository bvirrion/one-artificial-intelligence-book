"""What the chapter claims, and each check rejecting a broken version: ModernGPT with the plain choices is the lab's
GPT draw for draw; every choice keeps the model causal and changes the parts it names; rotary scores depend on the
offset only; the harness refuses unknown changes; the accept rule's two mutants (one seed reused, arms evaluated on
different windows). The cached runs are `reference`."""
import statistics
import sys
from pathlib import Path

import pytest
import torch
from lab import checks
from lab.ddp import digest
from lab.gpt import GPT
from lab.modern import GroupedAttention, ModernConfig, ModernGPT, RMSNorm, RotaryAttention, SwiGLU, rotary

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from harness import CHANGES, accept, config, floor  # noqa: E402

SMALL = dict(vocab_size=40, d=16, heads=4, layers=2, block_size=12)


def test_plain_choices_build_the_lab_gpt():
    cfg = ModernConfig(528, 64, 4, 2, 64)
    torch.manual_seed(1)
    a = GPT(cfg)
    torch.manual_seed(1)
    b = ModernGPT(cfg)
    assert digest(a) == digest(b)
    torch.manual_seed(1)
    c = ModernGPT(ModernConfig(528, 64, 4, 2, 64, norm="rms"))
    assert digest(a) != digest(c)


@pytest.mark.parametrize("change", list(CHANGES) + ["all"])
def test_each_choice_is_causal_and_changes_its_part(change):
    choices = {k: v for c in CHANGES for k, v in CHANGES[c].items()} if change == "all" else CHANGES[change]
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(**SMALL, **choices))
    checks.assert_causal(model, 40, length=12)
    block = model.blocks[0]
    assert isinstance(block.norm1, RMSNorm) == (choices.get("norm") == "rms")
    assert isinstance(block.feed_forward, SwiGLU) == (choices.get("ff") == "swiglu")
    assert (model.head.weight is model.token.weight) == bool(choices.get("tie"))
    assert hasattr(model, "position") == (choices.get("position") != "rotary")
    assert isinstance(block.attention, RotaryAttention) == (choices.get("position") == "rotary")
    if "groups" in choices:
        assert isinstance(block.attention, GroupedAttention) and block.attention.groups == 2


def test_rotary_scores_depend_on_offset_only():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 8).expand(1, 1, 10, 8), torch.randn(1, 1, 1, 8).expand(1, 1, 10, 8)
    s = (rotary(q) @ rotary(k).transpose(-2, -1))[0, 0]
    assert torch.allclose(s[6, 1], s[8, 3], atol=1e-5) and not torch.allclose(s[6, 1], s[6, 3], atol=1e-3)
    assert torch.allclose(rotary(q).norm(dim=-1), q.norm(dim=-1), atol=1e-5)


def test_a_model_that_forgets_rotary_has_no_order():
    """The mutant: rotary chosen, the table deleted, and the attention left plain. With one block (with two, the mask
    leaks order, chapter 9), swapping two earlier tokens cannot change the last position's output."""
    one = {**SMALL, "layers": 1}
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(**one, position="rotary")).eval()
    plain = ModernGPT(ModernConfig(**one, position="rotary", groups=4)).eval()
    for block in plain.blocks:
        block.attention.__class__ = GroupedAttention
    x = torch.tensor([[1, 2, 3, 4, 5, 6]])
    swapped = torch.tensor([[2, 1, 3, 4, 5, 6]])
    with torch.no_grad():
        moved = (model(x)[0, -1] - model(swapped)[0, -1]).abs().max()
        unmoved = (plain(x)[0, -1] - plain(swapped)[0, -1]).abs().max()
    assert moved > 1e-5 and unmoved < 1e-7  # small weights at the start: small, but real, differences


def test_config_rejects_unknown_values_and_changes():
    with pytest.raises(ValueError):
        ModernConfig(**SMALL, norm="batch")
    with pytest.raises(KeyError, match="swish"):
        config(("swish",))
    assert config(("redraw",)) == ModernConfig(528, 64, 4, 2, 64)


def test_the_rule_and_the_reused_seed_mutant():
    nulls = [0.004, -0.006, 0.002, -0.001, 0.007, -0.003, 0.000, 0.005, -0.004, 0.001]
    threshold = floor(nulls)
    assert threshold == pytest.approx(2 * statistics.stdev(nulls) / 3**0.5)
    assert not accept([0.003, 0.002, 0.004], threshold)
    reused = floor([nulls[0]] * 3)  # one seed's A/A result counted three times
    assert reused == 0 and accept([0.003, 0.002, 0.004], reused)


def test_the_two_clauses():
    """A change for the loss must gain more than the floor; a change for a saving must cost less than it. The
    mutant: a rule that judges a saving by its gain drops GQA's cost of a hundredth."""
    from decide import SAVES, keep

    assert keep("swiglu", 0.02, 0.0134) and not keep("swiglu", 0.01, 0.0134) and not keep("rmsnorm", -0.001, 0.0134)
    assert keep("gqa", -0.0104, 0.0134) and not keep("gqa", -0.02, 0.0134) and not keep("tie", -0.0315, 0.0134)
    assert set(SAVES) == {"gqa", "tie"}

    def one_clause(change, mean_gain, threshold):
        return mean_gain > threshold

    assert not one_clause("gqa", -0.0104, 0.0134)
