"""What ch. 27 relies on, on small constructed inputs: the units helper parses compound
units, carries dimensions through multiplication and division, reads a quantity in any
unit of the same dimensions, and refuses to add, compare or read across dimensions;
and the step that compares the two retraining plans labels frauds as the exponential
delay says."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from envelope import Q, UnitError, parse, q  # noqa: E402


def test_parse_compound_units():
    assert parse("req/s") == (1.0, {"req": 1, "s": -1})
    scale, dims = parse("usd/GB*month")
    assert math.isclose(scale, 1 / (1e9 * 30 * 86_400)) and dims == {
        "usd": 1, "B": -1, "s": -1}
    assert parse("ms/req") == (1e-3, {"s": 1, "req": -1})
    assert parse("") == (1.0, {})
    assert parse("s/s") == (1.0, {})  # dimensions that cancel are dropped


def test_rates_and_conversions():
    rate = q(1.6e8, "req") / q(1, "day")
    assert math.isclose(rate.to("req/s"), 1.6e8 / 86_400)
    assert math.isclose(rate.to("req/min"), 1.6e8 / 1440)
    assert math.isclose(q(86_400_000, "ms").to("day"), 1.0)
    assert math.isclose((q(2_000, "cand/req") * q(20, "us/cand")).to("ms/req"), 40.0)
    assert math.isclose(q(3, "GB").to("MB"), 3_000)


def test_numbers_and_dimensionless_results():
    cores = q(4630, "req/s") * q(40, "ms/req")
    assert cores.dims == () and math.isclose(cores.to(""), 185.2)
    assert math.isclose((2 * q(1, "h")).to("min"), 120)
    assert math.isclose((q(1, "h") / 4).to("min"), 15)
    assert isinstance(q(1, "s") * 3, Q)


def test_mismatched_dimensions_raise():
    with pytest.raises(UnitError):
        q(1, "day") + q(40, "ms/req")
    with pytest.raises(UnitError):
        assert q(1, "GB") < q(1, "s")
    with pytest.raises(UnitError):
        q(1, "req/s").to("ms/req")
    with pytest.raises(UnitError):
        q(1, "s") + 1
    assert (q(1, "s") + q(500, "ms")).to("ms") == pytest.approx(1500)
    assert q(1, "ms") < q(1, "s")


def test_labelled_share_follows_the_delay(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(HERE / "steps"))
    src = (HERE / "steps" / "s05_fraud.py").read_text(encoding="utf8")
    space = {}
    exec(compile(src, "s05_fraud.py", "exec"), space)  # noqa: S102
    capsys.readouterr()
    labelled = space["labelled"]
    assert labelled(0) == 0.0 and labelled(60) == 1.0 and labelled(200) == 1.0
    assert math.isclose(float(labelled(20)), 1 - math.exp(-1))
    ages = np.arange(0, 60)
    assert np.all(np.diff(labelled(ages)) > 0)
