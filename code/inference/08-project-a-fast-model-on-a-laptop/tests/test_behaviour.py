"""What chapter 8 claims, on an untrained model of BASE's shape and without the corpus: this is what CI checks.
The C++ and Rust models are compiled into tmp_path; the tests skip if the compiler is missing."""
import ast
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.export import export_weights, latency_model, order, read_header
from lab.kv import SPECIALS, generate_cached

STEPS = Path(__file__).resolve().parents[1] / "steps"
HEADER = Path(__file__).resolve().parents[3] / "lab" / "engine" / "forward.hpp"
PROMPT = [330, 428, 291, 259, 262, 109, 403, 434]
needs_gcc = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")
needs_rustc = pytest.mark.skipif(not shutil.which("rustc"), reason="no rustc")


@pytest.fixture(scope="module")
def model():
    return latency_model()


@pytest.fixture(scope="module")
def weights(model, tmp_path_factory):
    return export_weights(model, tmp_path_factory.mktemp("w") / "latency.oaiw")


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    exe = tmp_path_factory.mktemp("cpp") / "forward"
    subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(exe), str(STEPS / "s08_forward.cpp")], check=True)
    return exe


def run(exe, *args, **env):
    return subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True,
                          env={**os.environ, **env})


def tokens(stdout):
    return [int(t) for t in stdout.splitlines()[0].replace("[", " ").replace("]", " ").replace(",", " ")
            .split(":")[1].split()]


def test_header_is_the_step_above_main():
    source = (STEPS / "s08_forward.cpp").read_text(encoding="utf8")
    assert HEADER.read_text(encoding="utf8") == "#pragma once\n" + source.split("#ifndef OAI_NO_MAIN")[0].rstrip("\n") + "\n"


def test_greedy_reference_equals_the_cache(model):
    tree = ast.parse((STEPS / "s01_acceptance.py").read_text(encoding="utf8"))
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    names = {"torch": torch, "SPECIALS": SPECIALS, "PROMPT": torch.tensor([PROMPT]), "MARGIN": 0.01}
    exec(compile(ast.Module(defs, []), "s01", "exec"), names)
    reference = names["greedy"](model, torch.tensor([PROMPT]), 30)
    assert reference == generate_cached(model, torch.tensor([PROMPT]), 30, temperature=0)[0, 8:].tolist()
    assert "pass" in names["accept"]("x", reference, 2.6, reference, 2.5)
    assert "FAIL" in names["accept"]("x", [-1] + reference[1:], 2.52, reference, 2.5)
    assert "pass" in names["accept"]("x", [-1] + reference[1:], 2.505, reference, 2.5)


@needs_gcc
def test_cpp_parity(model, weights, engine, tmp_path):
    out = run(engine, weights, tmp_path / "logits.bin")
    assert out.returncode == 0, out.stdout
    cpp = torch.from_numpy(np.fromfile(tmp_path / "logits.bin", dtype="<f4").reshape(128, 528))
    ids = PROMPT + cpp[7:-1, :512].argmax(dim=1).tolist()
    with torch.no_grad():
        ref = model(torch.tensor([ids]))[0]
    assert (cpp - ref).abs().max() < 1e-4
    assert ids[8:] == generate_cached(model, torch.tensor([PROMPT]), 120, temperature=0)[0, 8:].tolist()
    assert tokens(out.stdout) == ids[8:14] + ids[122:]


@needs_gcc
def test_cpp_refuses_stale_short_and_long_files(weights, engine, tmp_path):
    stale = run(engine, weights, tmp_path / "l.bin", "000000000000")
    assert stale.returncode == 1 and "expected 000000000000: stale" in stale.stdout
    assert run(engine, weights, tmp_path / "l.bin", read_header(weights)["sha256"][:12]).returncode == 0
    short = tmp_path / "short.oaiw"
    short.write_bytes(weights.read_bytes()[:2_000_000])
    out = run(engine, short)
    assert out.returncode == 1 and "short read" in out.stdout
    longer = tmp_path / "long.oaiw"
    longer.write_bytes(weights.read_bytes() + b"\0")
    assert "longer than its header says" in run(engine, longer).stdout


@needs_gcc
def test_cpp_swapped_file_loads_and_fails_parity(model, engine, tmp_path):
    names = [n.replace(".key.", ".tmp.").replace(".value.", ".key.").replace(".tmp.", ".value.") for n in order(model.cfg)]
    out = run(engine, export_weights(model, tmp_path / "s.oaiw", names), tmp_path / "logits.bin")
    assert out.returncode == 0
    cpp = torch.from_numpy(np.fromfile(tmp_path / "logits.bin", dtype="<f4").reshape(128, 528))
    ids = PROMPT + cpp[7:-1, :512].argmax(dim=1).tolist()
    with torch.no_grad():
        assert (cpp - model(torch.tensor([ids]))[0]).abs().max() > 1e-2


@needs_gcc
def test_cpp_timing_line_only_when_asked(weights, engine):
    assert "ms per token" not in run(engine, weights).stdout
    assert run(engine, weights, OAI_TIME="1").stdout.splitlines()[-1].endswith("ms per token")


@needs_gcc
@needs_rustc
def test_rust_writes_the_cpp_tokens(weights, engine, tmp_path):
    source = (STEPS / "s11_forward.rs").read_text(encoding="utf8")
    assert '"../../../.lab-cache/engine/base.oaiw"' in source
    (tmp_path / "f.rs").write_text(source.replace('"../../../.lab-cache/engine/base.oaiw"', f'"{weights}"'))
    subprocess.run(["rustc", "--edition", "2021", "-O", "-o", str(tmp_path / "f"), str(tmp_path / "f.rs")],
                   check=True)
    assert tokens(run(tmp_path / "f").stdout) == tokens(run(engine, weights).stdout)
