"""Chapter 27's helpers on their own: the inputs, the roofline parts, and the serving model's
regimes, memory check and cost per token. Pure Python, no step is run."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from inputs import BANDWIDTH, PEAK, PRICE_HOUR, part  # noqa: E402
from serving import P, decode, per_million  # noqa: E402


def test_inputs():
    assert PRICE_HOUR == {"H100": 4.59, "A100": 3.19}
    assert PEAK["H100"] == 989.5e12 and PEAK["A100"] == 312e12
    assert part("H100").peak_flops == PEAK["H100"] and part("A100").bandwidth == BANDWIDTH["A100"]


def test_decode_regimes():
    ops, nbytes = decode(1, 2048)
    assert round(P / 1e9, 2) == 6.71 and abs(nbytes - (2 * P + 2 * 2 * 32 * 2048 * 4096)) < 1
    h = part("H100")
    weights = ops[0]
    assert weights.nbytes / h.bandwidth > weights.flops / (h.peak_flops * h.utilisation)
    big = decode(512, 128)[0][0]
    assert big.flops / (h.peak_flops * h.utilisation) > big.nbytes / h.bandwidth


def test_cost_per_token():
    assert per_million("H100", 128, 2048) is None
    ratio = per_million("A100", 16, 2048) / per_million("H100", 16, 2048)
    assert abs(ratio - (3.19 / 2.039e12) / (4.59 / 3.35e12)) < 0.01
    assert per_million("H100", 1, 128) > 50 * per_million("H100", 512, 128)
