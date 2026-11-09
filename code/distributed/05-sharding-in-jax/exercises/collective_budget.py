"""Exercise: a test that fails on the hidden move. It compiles the step for the arrays it will really receive, then
for the weights the step returns, and fails when either program moves more bytes than a budget."""
import contextlib
import io
import os
from pathlib import Path

os.sched_setaffinity(0, {0})
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
os.environ["JAX_PLATFORMS"] = "cpu"

from jax.sharding import PartitionSpec as P  # noqa: E402

source = (Path(__file__).resolve().parents[1] / "steps" / "s08_data_map.py").read_text(encoding="utf8")
space = {"__name__": "s08"}
with contextlib.redirect_stdout(io.StringIO()):  # the model and its helpers; the one-device run prints nothing here
    exec(compile(source[: source.index("replicated = {")], "s08", "exec"), space)
put, collectives, nbytes, step = (space[k] for k in ("put", "collectives", "nbytes", "step"))


def within_budget(params, x, y, budget):
    """The bytes of the first program and of the program for the weights it returns; AssertionError above the budget."""
    first = nbytes(collectives(step, params, x, y))
    after, _ = step(params, x, y)
    second = nbytes(collectives(step, after, x, y))
    assert max(first, second) <= budget, f"{first:,} then {second:,} bytes, over the budget of {budget:,}"
    return first, second


replicated = {k: put(w, P()) for k, w in space["params"].items()}
y_rows = put(space["y"], P("x", None))
cases = [("batch by rows", put(space["x"], P("x", None))), ("batch by features", put(space["x"], P(None, "x")))]
for budget in (4_612, 80_000):
    for name, x in cases:
        try:
            first, second = within_budget(replicated, x, y_rows, budget)
            print(f"budget {budget:,}, {name}: pass, {first:,} then {second:,} bytes")
        except AssertionError as error:
            print(f"budget {budget:,}, {name}: FAIL, {error}")
