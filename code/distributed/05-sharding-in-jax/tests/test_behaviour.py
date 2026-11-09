"""What the chapter claims, on four virtual devices on one core: this is what CI checks. No test here reads a timing.

The device count is fixed when jax starts, so it is set here before the import, as every step does. Exact shapes of the
compiled collectives depend on the XLA of the pinned JAX: those tests are marked `reference`.
"""
import ast
import os
from pathlib import Path

os.sched_setaffinity(0, {0})
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

HERE = Path(__file__).resolve().parents[1]


def load(step, **override):
    """A step's definitions and the code before its last definition; `override` replaces names in it."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


@pytest.fixture(scope="module")
def two_d():
    """The two-axis step with every name it defines before its last run, trained 50 steps."""
    space = load("s11_two_d.py", STEPS=50)
    lines = (HERE / "steps/s11_two_d.py").read_text(encoding="utf8").splitlines()
    exec(compile("\n".join(lines[lines.index("def put2(x, spec):") + 3:-1]), "both", "exec"), space)  # the mapping, not the run
    space["target"] = space["train"](space["params"], space["x"], space["y"])
    return space


def shapes(space, mesh, spec):
    x = jax.device_put(space["a"], NamedSharding(mesh, spec))
    return {s.device.id: (s.data.shape, s.index) for s in x.addressable_shards}


def test_shard_shapes():
    space = load("s04_two_axes.py")
    mesh = space["mesh"]
    assert {v[0] for v in shapes(space, mesh, P("x", None)).values()} == {(2, 12)}
    assert {v[0] for v in shapes(space, mesh, P(None, "x")).values()} == {(8, 3)}
    assert {v[0] for v in shapes(space, mesh, P()).values()} == {(8, 12)}
    grid = Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "model"))
    both = shapes(space, grid, P("data", "model"))
    assert {v[0] for v in both.values()} == {(4, 6)} and len({str(v[1]) for v in both.values()}) == 4
    rows = shapes(space, grid, P("data", None))
    assert str(rows[0][1]) == str(rows[1][1]) != str(rows[2][1]) == str(rows[3][1])


def test_propagation_and_collectives():
    space = load("s06_read_text.py")
    put, found = space["put"], space["collectives"]
    product = jax.jit(lambda a, b: a @ b)  # as in the step
    a, b = jnp.ones((8, 12)), jnp.ones((12, 16))
    assert product(put(a, P("x", None)), put(b, P())).sharding.spec == P("x", None)
    assert product(put(a, P(None, "x")), put(b, P("x", None))).sharding.spec == P()
    assert found(product, put(a, P("x", None)), put(b, P())) == []
    assert [k for k, _, _ in found(product, put(a, P(None, "x")), put(b, P("x", None)))] == ["all-reduce"]


def test_maps_reach_the_target(two_d):
    s = two_d
    put = s["put"]
    target = s["target"]
    data = s["train"](s["replicated"], put(s["x"], P("x", None)), put(s["y"], P("x", None)))
    model = s["train"](s["split"], put(s["x"], P()), put(s["y"], P()))
    both = s["train"](s["both"], s["put2"](s["x"], P("data", None)), s["put2"](s["y"], P("data", None)))
    assert max(abs(data - target), abs(model - target), abs(both - target)) < 1e-6


def test_maps_collectives(two_d):
    s = two_d
    put, step, found = s["put"], s["step"], s["collectives"]
    data = found(step, s["replicated"], put(s["x"], P("x", None)), put(s["y"], P("x", None)))
    model = found(step, s["split"], put(s["x"], P()), put(s["y"], P()))
    assert {k for k, _, _ in data} == {"all-reduce"} and len(data) == 4  # three gradients and the loss
    assert len(model) == 1 and model[0][0] == "all-reduce"


@pytest.mark.reference
def test_bytes_exact(two_d):
    s = two_d
    put, step, found, nbytes = s["put"], s["step"], s["collectives"], s["nbytes"]
    assert nbytes(found(step, s["replicated"], put(s["x"], P("x", None)), put(s["y"], P("x", None)))) == 4_612
    assert nbytes(found(step, s["split"], put(s["x"], P()), put(s["y"], P()))) == 1_024
    both = found(step, s["both"], s["put2"](s["x"], P("data", None)), s["put2"](s["y"], P("data", None)))
    assert nbytes(both) == 2_820


def test_mutant_swapped_axes(two_d):
    """The weights along `data` and the batch along `model`: the groups that add partial outputs change sides."""
    s = two_d
    step, found, put2, params = s["step"], s["collectives"], s["put2"], s["params"]
    swapped = {"w1": put2(params["w1"], P(None, "data")), "b1": put2(params["b1"], P("data")),
               "w2": put2(params["w2"], P("data", None))}
    right = found(step, s["both"], put2(s["x"], P("data", None)), put2(s["y"], P("data", None)))
    wrong = found(step, swapped, put2(s["x"], P("model", None)), put2(s["y"], P("model", None)))
    outputs = [g for _, shape, g in right if shape.startswith("f32[128,1]")]
    mutant = [g for _, shape, g in wrong if shape.startswith("f32[128,1]")]
    assert outputs and mutant and outputs != mutant


def test_not_divisible():
    space = load("s08_data_map.py")
    with pytest.raises(ValueError, match="divisible by 4"):
        space["put"](jnp.ones((254, 16)), P("x", None))


def test_hidden_move(two_d):
    s = two_d
    put, step, found, nbytes = s["put"], s["step"], s["collectives"], s["nbytes"]
    rows = put(s["x"], P("x", None))
    by_feature, y = put(s["x"], P(None, "x")), put(s["y"], P("x", None))
    assert nbytes(found(step, s["replicated"], by_feature, y)) > 10 * nbytes(found(step, s["replicated"], rows, y))
    after, _ = step(s["replicated"], by_feature, y)
    assert after["w1"].sharding.spec != P()  # the weights come back split: the next step is another program
    pinned = jax.jit(s["update"], in_shardings=(NamedSharding(s["mesh"], P()), rows.sharding, rows.sharding))
    with pytest.raises(ValueError, match="does not match"):
        pinned(s["replicated"], by_feature, y)
