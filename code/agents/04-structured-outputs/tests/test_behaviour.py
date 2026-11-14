"""What chapter 4's steps claim, with no model: the stand-in writer's modes come at their rates and each is caught
where the chapter says; a correct reply is the order; the lazy pattern fails on nested objects and the decoder reads
JSON out of prose; repair at a fix rate of 1 needs one round and leaves only the cancelled orders; the unbounded loop
reaches its cap; the lenient reader coerces. BASE's constrained run (s07) is a reference test in test_solutions."""
import io
import json
import random
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from writer import MODES, ORDERS, ask, repair, write  # noqa: E402


def load(name):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="test")


S09 = load("s09_semantic.py")
SCHEMA, decode, semantic, validate = S09["SCHEMA"], S09["decode"], S09["semantic"], S09["validate"]


def stage(text, order):
    """Where a reply is caught: parser, validator, semantic, source, or nowhere."""
    try:
        r = decode(text)
    except (json.JSONDecodeError, ValueError):
        return "parser"
    if validate(r, SCHEMA):
        return "validator"
    if semantic(r):
        return "semantic"
    return "source" if r != order else "right"


def test_a_correct_reply_is_the_order_and_valid():
    for o in ORDERS[:200]:
        r = json.loads(write(o, None))
        assert r == o and (validate(r, SCHEMA) == []) == (o["status"] != "cancelled") and not semantic(r)


@pytest.mark.parametrize("mode,where", [
    ("trailing comma", {"parser"}), ("cut short", {"parser"}), ("prose around", {"right"}),
    ("string number", {"validator"}), ("decimal price", {"validator"}), ("extra field", {"validator"}),
    ("missing field", {"validator"}), ("wrong total", {"semantic", "right"}), ("shipped first", {"semantic"}),
    ("wrong qty", {"source"})])
def test_each_mode_is_caught_where_the_chapter_says(mode, where):
    for o in ORDERS[:300]:
        if o["status"] != "cancelled":
            got = stage(write(o, mode), o)
            assert got in where, (mode, got)
            if mode == "wrong total":
                assert (got == "right") == (o["qty"] == 1)


def test_modes_come_at_their_rates():
    n = 20000
    orders = [ORDERS[i % 1000] for i in range(n)]
    seen = [ask(o, i, seed=7)[1] for i, o in enumerate(orders)]
    for mode, rate in MODES.items():
        assert abs(seen.count(mode) / n - rate) < 4 * (rate / n) ** 0.5, mode


def test_lazy_fails_on_every_reply_and_the_decoder_reads_prose():
    g = load("s02_extract.py")
    for i, o in enumerate(ORDERS[:50]):
        with pytest.raises(json.JSONDecodeError):
            g["lazy"](ask(o, i)[0])
    prose = write(ORDERS[0], "prose around")
    assert g["decode"](prose) == ORDERS[0]
    with pytest.raises(json.JSONDecodeError):
        g["greedy"](prose)


def test_repair_at_rate_one_needs_one_round_and_leaves_the_cancelled():
    g = load("s05_repair.py")
    done = g["run"](1.0, rounds=3)[0]
    cancelled = [o["status"] == "cancelled" for o in ORDERS]
    assert all((d is None) == c for d, c in zip(done, cancelled, strict=True))
    assert all(d in (0, 1) for d in done if d is not None)
    assert g["run"](0.0, rounds=3)[0] == [0 if d == 0 else None for d in g["run"](0.0, rounds=0)[0]]
    o = next(o for o in ORDERS if o["status"] != "cancelled")
    assert repair(o, "cut short", random.Random(0), 1.0) == write(o, None)
    assert repair(o, "cut short", random.Random(0), 0.0) == write(o, "cut short")


def test_the_unbounded_loop_reaches_its_cap():
    out = io.StringIO()
    with redirect_stdout(out):
        runpy.run_path(str(HERE / "steps" / "s06_unbounded.py"), run_name="test")
    assert "round 1000," in out.getvalue() and "'cancelled' is not one of" in out.getvalue()


def test_the_lenient_reader_coerces():
    lenient = load("s10_strict.py")["lenient"]
    o = ORDERS[0]
    assert lenient(json.loads(write(o, "string number"))) == o
    assert lenient(json.loads(write(o, "decimal price")))["price"] == o["price"] // 100
