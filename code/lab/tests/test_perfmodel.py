"""lab.perfmodel: the roofline per operator with its cost per call, gpt_ops against lab.accounting, the fitted
overhead, the ring formula against lab.netsim, overlap's two ends, the bubble, Narayanan et al.'s Table 1 parameter
counts and training times, and the sensitivity table."""
import pytest
from lab.accounting import flops
from lab.base_model import BASE, SMALL
from lab.netsim import Network
from lab.perfmodel import (
    Hardware,
    Op,
    bubble_fraction,
    calls,
    fit_overhead,
    gpt_ops,
    megatron_flops,
    megatron_params,
    netsim_ring,
    overlapped,
    pipeline_time,
    ring_all_reduce,
    sensitivity,
    training_seconds,
    tree_all_reduce,
)

HW = Hardware("toy", 100.0, 10.0, op_overhead=0.5, utilisation=0.5)


def test_op_time_is_the_larger_roof_plus_the_call_cost():
    assert HW.op_time(Op("compute", 500.0, 10.0)) == pytest.approx(10.0 + 0.5)   # 500 / 50 against 10 / 10
    assert HW.op_time(Op("memory", 10.0, 50.0, count=3)) == pytest.approx(3 * (5.0 + 0.5))
    assert HW.compute_time([Op("a", 0, 0, 4)]) == pytest.approx(2.0)
    assert HW.with_(utilisation=1.0).op_time(Op("c", 500.0, 10.0)) == pytest.approx(5.5) and HW.utilisation == 0.5


def test_gpt_ops_against_accounting():
    for cfg, B, T in ((SMALL, 16, 64), (BASE, 8, 128), (SMALL, 3, 17)):
        fwd = gpt_ops(cfg, B, T, train=False)
        total = sum(op.flops * op.count for op in fwd)
        assert total == flops(cfg, T, B)["total"] + 4 * B * T * cfg.vocab_size
        step = gpt_ops(cfg, B, T)
        back = [op for op in step if op.name.endswith(", backward")]
        assert sum(o.flops * o.count for o in back) == 2 * total
        assert calls(step) == 2 * calls(fwd) + 2 * cfg.layers * 6 + 4
    assert calls(gpt_ops(SMALL, 1, 1, train=False)) == 1 + 12 * SMALL.layers + 3


def test_fit_overhead_recovers_a_known_cost():
    steps = [gpt_ops(SMALL, B, 64) for B in (2, 8, 32)]
    hw = Hardware("x", 50e9, 20e9, op_overhead=7e-6)
    measured = [hw.compute_time(ops) for ops in steps]
    assert fit_overhead(steps, measured, hw.with_(op_overhead=0.0)) == pytest.approx(7e-6, rel=1e-9)


def test_ring_formula_equals_netsim_on_a_ring():
    net = Network()
    hosts = [f"h{i}" for i in range(4)]
    for h in hosts:
        net.host(h)
    for i, h in enumerate(hosts):
        net.link(h, hosts[(i + 1) % 4], 1e9, 3e-6)
    n = 64e6
    assert netsim_ring(net, hosts, n) == pytest.approx(ring_all_reduce(n, 4, 3e-6, 1e9), rel=1e-12)
    assert ring_all_reduce(n, 1, 1.0, 1.0) == 0.0 == netsim_ring(net, hosts[:1], n)
    assert tree_all_reduce(n, 5, 0.0, 1.0) == pytest.approx(2 * 3 * n) and tree_all_reduce(n, 4, 0, 1) == 4 * n


def test_overlap_ends_and_refusal():
    assert overlapped(10.0, 4.0, 0.0) == 14.0 and overlapped(10.0, 4.0, 1.0) == 10.0
    assert overlapped(3.0, 4.0, 1.0) == 4.0 and overlapped(10.0, 4.0, 0.5) == 12.0
    with pytest.raises(ValueError):
        overlapped(1.0, 1.0, 1.5)


def test_bubble_matches_the_pipeline_time():
    for K, M in ((1, 1), (4, 8), (8, 32), (64, 512)):
        total = pipeline_time(1.0, K, M)
        assert bubble_fraction(K, M) == pytest.approx((total - M) / total)
    assert bubble_fraction(4, 4 * 4) == pytest.approx(3 / 19)


TABLE_1 = [  # Narayanan et al. 2021, Table 1: billions of parameters, hidden size, layers (V 51,200, s 2048)
    (1.7, 2304, 24), (3.6, 3072, 30), (7.5, 4096, 36), (18.4, 6144, 40), (39.1, 8192, 48),
    (76.1, 10240, 60), (145.6, 12288, 80), (310.1, 16384, 96), (529.6, 20480, 105), (1008.0, 25600, 128)]


def test_megatron_parameters_and_training_times():
    for billions, h, layers in TABLE_1:
        assert megatron_params(layers, h, 51200, 2048) / 1e9 == pytest.approx(billions, abs=0.051)
    assert training_seconds(300e9, 175e9, 1024, 140e12) / 86400 == pytest.approx(34, abs=0.5)
    assert training_seconds(450e9, 1008e9, 3072, 163e12) / 86400 == pytest.approx(84, abs=0.5)
    f = megatron_flops(1, 2048, 1, 1, 0)
    assert f == pytest.approx(96 * 2048 * (1 + 2048 / 6))


def test_sensitivity_moves_one_input_at_a_time():
    out = sensitivity(lambda a, b: a + 10 * b, {"a": 4.0, "b": 2.0}, spread=0.5)
    assert out == {"a": (22.0, 26.0), "b": (14.0, 34.0)}
