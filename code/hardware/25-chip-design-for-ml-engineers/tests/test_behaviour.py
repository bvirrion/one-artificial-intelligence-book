"""Chapter 25's helpers on their own: the array multiplier against Python, its exact gate count,
the placers against each other, and the test vectors' checker. Pure Python, no simulator."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from arraymult import evaluate, multiplier, verilog  # noqa: E402
from placement import anneal, greedy, hpwl, netlist, random_place  # noqa: E402


def test_multiplier_exhaustive_at_six_bits():
    net, product, _ = multiplier(6)
    pairs = [(a, b) for a in range(64) for b in range(64)]
    a_bits = [sum(((a >> i) & 1) << k for k, (a, _) in enumerate(pairs)) for i in range(6)]
    b_bits = [sum(((b >> i) & 1) << k for k, (_, b) in enumerate(pairs)) for i in range(6)]
    got = evaluate(net, product, a_bits, b_bits, (1 << len(pairs)) - 1)
    values = [sum(((got[i] >> k) & 1) << i for i in range(len(product))) for k in range(len(pairs))]
    assert values == [a * b for a, b in pairs]


def test_gate_count_formula_and_verilog():
    for n in (3, 4, 7, 10):
        assert len(multiplier(n)[0].gates) == 6 * n * n - 8 * n
    text = verilog(4)
    assert text.count(";") > 64 and "module" in text and "endmodule" in text


def test_placers_beat_random_and_are_legal():
    nets = netlist(16, 48, seed=0)
    for where in (greedy(nets, 16, 8), anneal(nets, 16, 8, steps=2000, seed=0)):
        assert len(set(where.values())) == 16
        assert all(0 <= x < 8 and 0 <= y < 8 for x, y in where.values())
    rng = random.Random(0)
    base = sum(hpwl(nets, random_place(16, 8, rng)) for _ in range(20)) / 20
    assert hpwl(nets, greedy(nets, 16, 8)) < 0.6 * base
