"""What chapter 10's kernels do under Triton's interpreter, on any machine: each equals torch,
each staged failure fails the way the text says, each mutant is caught by its own kernel's
test, and the tile-order counts hold. Nothing is compiled or timed here."""
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TRITON_INTERPRET", "1")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import torch  # noqa: E402
from mutants import MUTANTS  # noqa: E402
from s01_add import add  # noqa: E402
from s04_softmax import softmax  # noqa: E402
from s07_matmul import matmul  # noqa: E402
from s08_grouped import grouped, row_major  # noqa: E402

ENV = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def run(path):
    return subprocess.run([sys.executable, path], cwd=HERE, capture_output=True, text=True,
                          env=ENV).stdout


def test_kernels_equal_torch():
    g = torch.Generator().manual_seed(1)
    for n in (1, 255, 257, 1000):
        x, y = torch.randn(n, generator=g), torch.randn(n, generator=g)
        assert torch.equal(add(x, y), x + y)
    for cols in (1, 7, 1025):
        x = torch.randn(3, cols, generator=g) * 30
        assert torch.allclose(softmax(x), torch.softmax(x, 1), atol=1e-6)
    a, b = torch.randn(33, 17, generator=g), torch.randn(17, 5, generator=g)
    assert torch.allclose(matmul(a, b), a @ b, atol=1e-4)


def test_staged_failures():
    out = run("steps/s03_no_mask.py")
    assert "first 1,000 right: True" in out and "now hold: [-2.0]" in out
    out = run("steps/s05_no_max.py")
    assert "89.0: 1 nan, 999 zeros" in out and "10.0: 0 nan" in out
    assert "power of 2" in run("steps/s06_arange_error.py")


def test_each_mutant_caught_by_its_kernel():
    out = run("steps/s12_tests.py")
    assert "the kernels as written fail: nothing" in out
    for name, kernel in (("add without a mask", "add"), ("softmax without max", "softmax"),
                         ("matmul, wrong stride", "matmul"), ("matmul, float16 accum.", "matmul")):
        assert name in MUTANTS
        line = next(x for x in out.splitlines() if name in x)
        assert line.endswith(f"['{kernel}']")


def test_tile_orders():
    def panels(order, wave, **kw):
        tiles = [order(p, 16, 16, **kw) for p in range(wave)]
        return len({m for m, _ in tiles}) + len({n for _, n in tiles})
    assert panels(row_major, 32) == 18 and panels(grouped, 32, group=4) == 12
    assert panels(row_major, 128) == panels(grouped, 128, group=4) == 24
    # every tile is visited exactly once in either order
    assert sorted(grouped(p, 16, 16) for p in range(256)) == sorted(
        row_major(p, 16, 16) for p in range(256))
