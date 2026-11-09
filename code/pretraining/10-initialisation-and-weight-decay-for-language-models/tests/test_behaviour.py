"""What the chapter claims about the first loss, the residual stream, residual scaling and the optimiser's groups, on
small models: CI checks this."""
import ast
import math
from pathlib import Path

import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.modern import ModernConfig, ModernGPT
from lab.run import param_groups, residual_scale_
from torch import nn

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))

    def named(target):
        return getattr(target, "id", "") in names or any(getattr(e, "id", "") in names for e in getattr(target, "elts", []))

    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(named(t) for t in n.targets))]
    namespace = {"__name__": "steps", **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def model(layers=4, block_size=16):
    torch.manual_seed(1)
    return GPT(GPTConfig(528, d=32, heads=4, layers=layers, block_size=block_size))


def last_std(m):
    with torch.no_grad():
        x = m.token(torch.randint(528, (4, 16))) + m.position(torch.arange(16))
        for block in m.blocks:
            x = block(x)
    return x.std().item()


def test_the_first_loss_is_near_ln_nv_plus_half_the_logit_variance():
    ns = defs("s01_first_loss.py", "N_V", "g", "x", "y", "first_loss")
    m = model(8, block_size=32)  # the step's random tokens are 32 long
    with torch.no_grad():
        s = m(ns["x"]).std().item()
    assert abs(ns["first_loss"](m) - (math.log(528) + s * s / 2)) < 0.01


def test_the_stream_grows_with_depth_and_the_scale_holds_it():
    deep, shallow = model(16), model(2)
    assert last_std(deep) > 1.5 * last_std(shallow)
    for m in (deep, shallow):
        residual_scale_(m)
    assert abs(last_std(deep) - last_std(shallow)) < 0.25 * last_std(shallow)


def test_the_steps_scale_matches_the_labs():
    ns = defs("s04_scale.py", "residual_scale_")
    a, b = model(6), model(6)
    ns["residual_scale_"](a)
    residual_scale_(b)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))
    assert torch.allclose(a.blocks[0].attention.out.weight, model(6).blocks[0].attention.out.weight / math.sqrt(12))


def test_the_lab_scales_a_swiglu_branch_by_its_down_map():
    torch.manual_seed(1)
    m = ModernGPT(ModernConfig(528, d=32, heads=4, layers=3, block_size=16, ff="swiglu"))
    before = m.blocks[1].feed_forward.down.weight.clone()
    residual_scale_(m)
    assert torch.allclose(m.blocks[1].feed_forward.down.weight, before / math.sqrt(6))


def test_groups_by_type_place_each_tensor_once_and_spare_norms_whatever_their_name():
    m = model(2)
    m.blocks[0].scale = nn.LayerNorm(32)  # a norm whose name a name-based rule would not recognise
    decay, keep = param_groups(m, 0.1)
    assert decay["weight_decay"] == 0.1 and keep["weight_decay"] == 0.0
    assert any(p is m.blocks[0].scale.weight for p in keep["params"])
    assert not any(p.ndim < 2 for p in decay["params"])
    assert not any(p is m.token.weight or p is m.position.weight for p in decay["params"])
    assert len(decay["params"]) + len(keep["params"]) == len(list(m.parameters()))


def test_a_tied_tensor_breaks_the_rule_by_type_and_not_the_labs():
    torch.manual_seed(1)
    tied = ModernGPT(ModernConfig(528, d=32, heads=4, layers=2, block_size=16, tie=True))
    by_type = defs("s09_groups.py", "by_type")["by_type"]
    with pytest.raises(ValueError, match="more than one parameter group"):
        torch.optim.AdamW(by_type(tied, 0.1), lr=1e-3)
    groups = param_groups(tied, 0.1)
    torch.optim.AdamW(groups, lr=1e-3)
    assert any(p is tied.token.weight for p in groups[1]["params"])


def test_book5s_rule_decays_the_tables_and_the_rule_by_type_does_not():
    ns = defs("s09_groups.py", "by_type", "LAB_RULE", "lab")
    m = model(2)
    lab_decay = ns["LAB_RULE"](m, 0.1)[0]["params"]
    typed_decay = ns["by_type"](m, 0.1)[0]["params"]
    assert any(p is m.token.weight for p in lab_decay) and not any(p is m.token.weight for p in typed_decay)
