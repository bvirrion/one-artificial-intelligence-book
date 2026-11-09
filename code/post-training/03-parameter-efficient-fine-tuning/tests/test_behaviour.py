"""What the chapter claims, within tolerances, on untrained models: this is what CI checks."""
import importlib.util
from pathlib import Path

import pytest
import torch
from lab.base_model import SMALL
from lab.chat import SPECIALS, load_tokenizer
from lab.gpt import GPT
from lab.lora import LoRALinear, adapters, add_lora, merge_lora, set_adapter, trainable_share, unmerge_lora
from lab.sft import collate, example, finetune
from lab.tasks import make_tasks
from torch import nn

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step: str):
    """The step's definitions, without the part that runs."""
    src = (STEPS / step).read_text(encoding="utf8").split("\ntorch.manual_seed")[0]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    exec(src, module.__dict__)
    return module


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


@pytest.fixture(scope="module")
def batch(tok):
    return collate([example(tok, t) for t in make_tasks(8, seed=1)], SPECIALS["pad"])


def untrained(seed=0):
    torch.manual_seed(seed)
    return GPT(SMALL)


def test_step_layer_equals_the_lab():
    step = load("s02_lora_linear.py")
    torch.manual_seed(0)
    linear = nn.Linear(64, 64, bias=False)
    a = step.LoRALinear(linear, r=4, alpha=8.0, generator=torch.Generator().manual_seed(1))
    b = LoRALinear(linear, r=4, alpha=8.0, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a.A, b.A) and torch.equal(a.B, b.B)


@pytest.mark.parametrize("step,learns", [("s02_lora_linear.py", True), ("s03_both_zero.py", False)])
def test_zero_start_and_both_zero(step, learns):
    mod = load(step)
    torch.manual_seed(0)
    linear = nn.Linear(16, 16, bias=False).requires_grad_(False)
    x = torch.randn(64, 16)
    target = linear(x) + x @ (0.1 * torch.randn(16, 2) @ torch.randn(2, 16))
    layer = mod.LoRALinear(linear, r=2, alpha=4.0, generator=torch.Generator().manual_seed(1))
    assert torch.equal(layer(x), linear(x))
    opt = torch.optim.Adam([layer.A, layer.B], lr=1e-2)
    first = None
    for _ in range(200):
        loss = ((layer(x) - target) ** 2).mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert (loss.item() < 0.01 * first) == learns


def test_adapter_leaves_the_base_untouched(tok, batch):
    model = untrained()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    with torch.no_grad():
        base_logits = model(batch[0])
    add_lora(model, r=4, alpha=8.0)
    assert trainable_share(model) == (4096, 171_264 + 4096)
    finetune(model, [example(tok, t) for t in make_tasks(64, seed=2)], steps=5, lr=1e-2, seed=1)
    for n, p in model.named_parameters():
        if not n.endswith((".A", ".B")):
            assert torch.equal(p, before[n.replace(".linear.", ".")]), n
    assert any(m.B.abs().sum() > 0 for m in adapters(model))
    set_adapter(model, False)
    with torch.no_grad():
        assert torch.equal(model(batch[0]), base_logits)


def test_seed_fixes_the_adapter():
    a, b = untrained(), untrained()
    add_lora(a, seed=3)
    add_lora(b, seed=3)
    assert all(torch.equal(x.A, y.A) for x, y in zip(adapters(a), adapters(b), strict=True))


def randomised(model):
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for m in adapters(model):
            m.B.copy_(0.2 * torch.randn(m.B.shape, generator=g))
    return model


def test_merge_agrees_and_unmerge_restores(batch):
    model = untrained()
    weights = [m.weight.detach().clone() for b in model.blocks for m in (b.attention.query, b.attention.value)]
    add_lora(model)
    randomised(model)
    with torch.no_grad():
        branch = model(batch[0])
        merge_lora(model)
        assert torch.allclose(model(batch[0]), branch, atol=1e-4)
        unmerge_lora(model)
    after = [m.linear.weight for b in model.blocks for m in (b.attention.query, b.attention.value)]
    assert all(torch.allclose(a, w, atol=1e-6) for a, w in zip(after, weights, strict=True))


def test_merge_without_the_scale_is_caught(batch):
    model = untrained()
    add_lora(model)
    randomised(model)
    with torch.no_grad():
        branch = model(batch[0])
        for m in adapters(model):
            m.linear.weight += m.B @ m.A
            m.merged = True
        assert (model(batch[0]) - branch).abs().max() > 0.1


def test_export_loads_into_a_plain_model(batch):
    model = untrained()
    add_lora(model)
    randomised(model)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        GPT(SMALL).load_state_dict(model.state_dict())
    merge_lora(model)
    state = {k.replace(".linear.", "."): v for k, v in model.state_dict().items() if not k.endswith((".A", ".B"))}
    plain = GPT(SMALL)
    plain.load_state_dict(state)
    with torch.no_grad():
        assert torch.equal(plain(batch[0]), model(batch[0]))
