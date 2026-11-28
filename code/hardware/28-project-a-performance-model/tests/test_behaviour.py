"""Chapter 28's helpers on their own: the points and their split, the model's parts, the fit
and the acceptance test's refusals. Pure Python, no step is run."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from acceptance import accept, fit  # noqa: E402
from lab.perfmodel import megatron_params  # noqa: E402
from points import POINTS, dev, test  # noqa: E402
from throughput import error, flops, parts  # noqa: E402


def test_points_and_split():
    assert len(POINTS) == 16 and len(dev) == 5 and len(test) == 11
    assert not {x.name for x in dev} & {x.name for x in test}
    for x in POINTS:
        assert x.t * x.p * x.cp * x.d == x.n and x.B % x.d == 0
    llama = [x for x in POINTS if x.paper == "F3"]
    assert [x.B // x.d for x in llama] == [32, 16, 16]  # Table 4's batch size / DP
    assert abs(megatron_params(126, 16384, 128000, 8192) / 405e9 - 1) < 0.01


def test_counting_and_parts():
    one_t = next(x for x in POINTS if x.name == "1T")
    llama = next(x for x in POINTS if x.paper == "F3")
    assert flops(llama) / flops(llama.__class__(**{**llama.__dict__, "recompute": True})) == 0.75
    compute, tp, dp = parts(one_t, 0.5)
    assert compute > tp > dp > 0
    assert parts(one_t, 0.5, comm=False)[1:] == (0.0, 0.0)
    assert parts(one_t, 0.5, v=2)[0] < compute  # interleaving shrinks the bubble


def test_fit_and_acceptance():
    f, o = fit(dev)
    assert (f, o) == (0.55, 0.0)
    assert max(abs(error(x, f, o)) for x in test if x.paper == "F1") < 0.15
    assert accept(dev, test, f, o).startswith("ACCEPTED")
    assert accept(test, test, *fit(test)).startswith("REFUSED")
    assert accept(dev, test, *fit(dev, comm=False), comm=False).startswith("REJECTED")
