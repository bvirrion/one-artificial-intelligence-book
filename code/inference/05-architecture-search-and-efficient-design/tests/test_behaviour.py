"""What chapter 5 claims, on untrained models and without the corpus: this is what CI checks."""
import importlib.util
from pathlib import Path

import torch
from lab.gpt import GPT, GPTConfig
from lab.nas import BLOCK

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, cut):
    """The step's definitions, up to `cut`."""
    src = (STEPS / step).read_text(encoding="utf8").split(cut)[0]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    exec(src, module.__dict__)
    return module


def test_the_deep_shape_makes_more_calls_per_token():
    s03 = load("s03_count_ops.py", "\n\ntorch.set_num_threads")
    torch.manual_seed(0)
    wide, deep = (s03.calls_per_token(GPT(cfg).eval(), n=8) for cfg in s03.PAIR)
    assert deep > 2.5 * wide


def test_the_largest_subnet_is_the_supernet():
    s08 = load("s08_supernet.py", "\n\ntorch.set_num_threads")
    torch.manual_seed(0)
    net = GPT(s08.SUPER).eval()
    ids = torch.randint(528, (2, BLOCK))
    with torch.no_grad():
        assert torch.allclose(s08.forward(net, ids, 2, 256), net(ids), atol=1e-5)


def test_a_narrow_subnet_trains_only_its_first_units():
    s08 = load("s08_supernet.py", "\n\ntorch.set_num_threads")
    torch.manual_seed(0)
    net = GPT(s08.SUPER)
    s08.forward(net, torch.randint(528, (2, BLOCK)), 1, 64).sum().backward()
    up = net.blocks[0].feed_forward[0].weight.grad
    assert up[:64].abs().sum() > 0 and up[64:].abs().sum() == 0
    assert net.blocks[1].feed_forward[0].weight.grad is None


def test_darts_operations_are_causal():
    s11 = load("s11_darts.py", "\n\ntorch.set_num_threads")
    torch.manual_seed(0)
    x = torch.randn(1, s11.T, s11.D)
    later = x.clone()
    later[:, 20:] += 1.0
    for kind in s11.OPS:
        op = s11.Op(kind)
        assert torch.allclose(op(x)[:, :20], op(later)[:, :20])


def test_copy_targets_and_network_shapes():
    s11 = load("s11_darts.py", "\n\ntorch.set_num_threads")
    x, y = s11.copy_batch(torch.Generator().manual_seed(1), n=3)
    assert torch.equal(y[:, s11.DELAY:], x[:, : -s11.DELAY])
    searched, fixed = s11.Net(), s11.Net(["conv", "pool"])
    assert searched.alpha.shape == (2, 3) and fixed.alpha is None
    assert [len(edge) for edge in fixed.edges] == [1, 1] and fixed(x).shape == (3, s11.T, s11.V)


def test_design_rule_counts():
    s14 = load("s14_design_rules.py", "\n\nd, h, n = BASE.d")
    from lab.base_model import BASE
    from lab.modern import ModernConfig, ModernGPT

    assert s14.params(ModernGPT(ModernConfig(*vars(BASE).values(), groups=1))) == 844_544
    assert s14.params(GPT(GPTConfig(528, 128, 4, 4, 128))) == 942_848
