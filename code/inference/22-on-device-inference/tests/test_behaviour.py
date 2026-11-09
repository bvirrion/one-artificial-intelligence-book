"""What chapter 22's steps claim, on chapter 8's untrained model of BASE's shape in tmp_path: a limit larger than
the weights can still refuse the model; the aligned copy keeps every byte and moves the arrays to byte 32; a mapped
model holds no anonymous memory for its weights and brings them in as file-backed pages when it runs; the budget,
the choice under a budget and the longest context follow their formulas. The C++ steps are compiled into tmp_path
with their paths pointed there; the tests skip without g++."""
import hashlib
import io
import runpy
import shutil
import subprocess
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from lab.export import export_weights, latency_model

STEPS = Path(__file__).resolve().parents[1] / "steps"
HEADER = Path(__file__).resolve().parents[3] / "lab" / "engine" / "forward.hpp"
needs_gcc = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")


def step(name):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / name), run_name="test")


def compiled(name, tmp, replace):
    source = (STEPS / name).read_text(encoding="utf8").replace("../../../lab/engine/forward.hpp", str(HEADER))
    for old, new in replace.items():
        source = source.replace(old, new)
    (tmp / name).write_text(source, encoding="utf8")
    exe = tmp / name.removesuffix(".cpp")
    subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(exe), str(tmp / name)], check=True)
    return subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=120).stdout


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    return export_weights(latency_model(), tmp_path_factory.mktemp("w") / "latency.oaiw")


def test_aligned_copy(weights, tmp_path):
    st = step("s02_budget.py")
    st["aligned_copy"].__globals__["engine_dir"] = lambda: tmp_path
    out = st["aligned_copy"](weights, "test").read_bytes()
    original = weights.read_bytes()
    assert out[:30] == original[:30] and out[30:32] == b"\0\0" and out[32:-32] == original[30:-32]
    assert out[-32:] == hashlib.sha256(out[:-32]).digest() and len(out) == len(original) + 2


def test_budget_choice_and_context():
    w, kv = step("s02_budget.py")["budget"](942_848, 4, 128, 128)
    assert w == 4 * 942_848 and kv == 2 * 4 * 128 * 128 * 4
    best = step("s04_bits.py")["best"]
    table = [("big", 3, 400, 3.0), ("small", 8, 180, 2.9), ("big", 4, 500, 2.5)]
    assert best(table, 450)[0:2] == ("small", 8) and best(table, 600)[0:2] == ("big", 4) and best(table, 100) is None
    ctx = step("s05_context.py")
    assert ctx["longest_context"](4, 4, 8, 16) == 4 * ctx["longest_context"](4, 4, 32, 16) + 1
    assert ctx["longest_context"](3, 4) == 0 and ctx["kv_per_token"]() == 2 * 32 * 4096 * 2


@needs_gcc
def test_a_limit_larger_than_the_weights_refuses(weights, tmp_path):
    out = compiled("s01_limit.cpp", tmp_path, {"../../../.lab-cache/engine/base.oaiw": str(weights)})
    lines = out.splitlines()
    assert weights.stat().st_size < 4 * 2**20
    assert "loaded" in lines[0] and "std::bad_alloc" in lines[-1]


@needs_gcc
def test_map_and_read_hold_their_weights_differently(weights, tmp_path):
    st = step("s02_budget.py")
    st["aligned_copy"].__globals__["engine_dir"] = lambda: tmp_path
    for name in ("base", "width512"):
        st["aligned_copy"](weights, name)
    out = compiled("s03_map.cpp", tmp_path, {"../../../.lab-cache/engine/inf22-": str(tmp_path / "inf22-")})
    rows = [line.split() for line in out.splitlines()[2:]]
    assert len(rows) == 8
    for r in rows:
        anon_load, file_load, anon_end, file_end = map(float, r[6:10])
        if r[1] == "read":
            assert anon_load > 3.4 and file_end - file_load < 1
        else:
            assert anon_load < 1 and file_end - file_load > 3.4
