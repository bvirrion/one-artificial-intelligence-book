"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import pytest
import torch
import torch.nn.functional as F
from lab.accounting import arithmetic_intensity, flops, memory_bytes, parameters, step_time
from lab.base_model import BASE
from lab.gpt import GPT, GPTConfig
from torch.utils.flop_counter import FlopCounterMode

CFG = GPTConfig(vocab_size=64, d=32, heads=4, layers=2, block_size=64)


def model(cfg=CFG):
    torch.manual_seed(0)
    return GPT(cfg)


def matrix_flops(cfg, T, B=1):
    """The matrix products of one forward pass, at 2 FLOPs per multiply-add."""
    d, ff, N = cfg.d, cfg.ff_mult * cfg.d, cfg.layers
    return B * (N * (8 * T * d * d + 4 * T * T * d + 4 * T * d * ff) + 2 * T * d * cfg.vocab_size)


def saved_activation_bytes(net, x):
    weights = {p.untyped_storage().data_ptr() for p in net.parameters()}
    kept = {}

    def pack(t):
        if t.untyped_storage().data_ptr() not in weights:
            kept[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        F.cross_entropy(net(x).flatten(0, 1), x.flatten())
    return sum(kept.values())


@pytest.mark.parametrize("cfg", [CFG, GPTConfig(528, 128, 4, 4, 128), GPTConfig(100, 48, 3, 3, 20)])
@pytest.mark.parametrize("counting", ["parameters", "with buffers"])
def test_the_parameter_count_is_numel_without_buffers(cfg, counting):
    net = model(cfg)
    counted = sum(p.numel() for p in net.parameters())
    if counting == "with buffers":
        counted += sum(b.numel() for b in net.buffers())
    assert (counted == parameters(cfg)["total"]) == (counting == "parameters")


@pytest.mark.parametrize("unit", ["FLOPs", "MACs"])
def test_the_counter_sees_exactly_our_matrix_products(unit):
    x = torch.zeros(2, 64, dtype=torch.long)
    with FlopCounterMode(display=False) as counter:
        model()(x)
    ours = matrix_flops(CFG, 64, 2) // (1 if unit == "FLOPs" else 2)
    assert (counter.get_total_flops() == ours) == (unit == "FLOPs")
    elementwise = flops(CFG, 64, 2)["total"] - matrix_flops(CFG, 64, 2)
    assert 0 < elementwise < 0.1 * flops(CFG, 64, 2)["total"]


def test_backward_is_two_forwards_unless_the_lower_layers_are_frozen():
    x = torch.randint(CFG.vocab_size, (2, 64), generator=torch.Generator().manual_seed(0))
    ratios = {}
    for frozen in (False, True):
        net = model()
        if frozen:
            for p in net.parameters():
                p.requires_grad_(False)
            net.head.weight.requires_grad_(True)
        with FlopCounterMode(display=False) as forward:
            net(x)
        with FlopCounterMode(display=False) as both:
            net(x).sum().backward()
        ratios[frozen] = (both.get_total_flops() - forward.get_total_flops()) / forward.get_total_flops()
    assert ratios[False] == 2.0
    assert ratios[True] == 2 * 2 * 64 * CFG.d * CFG.vocab_size / matrix_flops(CFG, 64, 2)


@pytest.mark.parametrize("estimate", ["lab", "without the attention weights"])
def test_memory_bytes_is_an_upper_estimate_of_what_autograd_keeps(estimate):
    B, T = 4, 64
    measured = saved_activation_bytes(model(), torch.randint(CFG.vocab_size, (B, T)))
    predicted = memory_bytes(CFG, B, T)["activations"]
    if estimate != "lab":
        predicted -= 4 * CFG.layers * 2 * B * CFG.heads * T * T
    assert (measured <= predicted) == (estimate == "lab")
    assert measured > 0.6 * memory_bytes(CFG, B, T)["activations"]


def test_the_fixed_footprint_is_exact_after_one_adamw_step():
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    x = torch.randint(CFG.vocab_size, (2, 16))
    F.cross_entropy(net(x).flatten(0, 1), x.flatten()).backward()
    opt.step()
    predicted = memory_bytes(CFG, 2, 16)
    state = sum(v.nbytes for s in opt.state.values() for v in s.values() if v.dim() > 0)
    assert sum(p.nbytes for p in net.parameters()) == predicted["parameters"] == sum(
        p.grad.nbytes for p in net.parameters()) == predicted["gradients"]
    assert state == predicted["optimiser"] == 2 * predicted["parameters"]
    assert memory_bytes(CFG, 2, 16, optimiser="sgd")["optimiser"] == 0


def test_intensity_is_half_at_one_token_and_rises_then_falls():
    for d in (64, 128, 512):
        assert abs(arithmetic_intensity(GPTConfig(528, d, d // 32, 4, 1), 1) - 0.5) < 0.1
        curve = [arithmetic_intensity(GPTConfig(528, d, d // 32, 4, T), T) for T in (1, 16, 64, 256, 2048)]
        assert curve[1] > curve[0] and max(curve) > curve[-1]
    wide, narrow = GPTConfig(528, 512, 4, 4, 256), GPTConfig(528, 128, 4, 4, 256)
    assert arithmetic_intensity(wide, 128) > arithmetic_intensity(narrow, 128)


def test_hooks_on_linear_layers_count_macs_and_miss_the_attention_products():
    net, x, macs = model(), torch.zeros(1, 64, dtype=torch.long), []
    handles = [m.register_forward_hook(lambda m, i, o: macs.append(i[0].numel() // m.in_features * m.weight.numel()))
               for m in net.modules() if isinstance(m, torch.nn.Linear)]
    with FlopCounterMode(display=False) as counter:
        net(x)
    for handle in handles:
        handle.remove()
    missing = counter.get_total_flops() - 2 * sum(macs)
    assert missing == CFG.layers * 4 * 64 * 64 * CFG.d
    assert counter.get_total_flops() / sum(macs) > 2


def test_the_budget_equation_inverts_step_time():
    rate, seconds = 18.0, 1200
    steps = seconds * rate * 1e9 / flops(BASE, 128, 8)["total"]
    assert abs(steps * step_time(BASE, 8, 128, rate) - seconds) < 1e-6
    assert 10_000 < steps < 11_000


def gpt2(layers, d, tied):
    block = 4 * d + 3 * d * d + 3 * d + d * d + d + 4 * d * d + 4 * d + 4 * d * d + d
    return 50_257 * d + 1_024 * d + layers * block + 2 * d + (0 if tied else 50_257 * d)


@pytest.mark.parametrize("tied", [True, False])
def test_gpt2_counts_round_to_the_repository_names_only_when_tied(tied):
    names = [124, 355, 774, 1558]
    counted = [round(gpt2(layers, d, tied) / 1e6) for layers, d in [(12, 768), (24, 1024), (36, 1280), (48, 1600)]]
    assert (counted == names) == tied
