"""What chapter 25's steps rely on, on models that need no training: the speculative draws give the target's
distribution with the residual and the predicted wrong one without it; the golden file belongs to LATENCY and its
check passes within tolerance; the proof of s11 accepts an honest cached server and rejects other weights; a
flipped bit is the one the prose names. The checks of BASE's own numbers are reference tests."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from lab.ddp import digest as weights_digest
from lab.export import latency_model
from lab.kv import SPECIALS, KVCache, forward_cached
from lab.quant import quantised_copy

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def functions(step, names, namespace):
    """Run only the named top-level functions of a step, in namespace: no model is loaded."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), namespace)
    return namespace


def test_speculative_draws_with_and_without_the_residual():
    ns = functions("s05_chi2.py", {"speculate"}, {"torch": torch})
    g = torch.Generator().manual_seed(0)
    p = torch.softmax(2 * torch.randn(40, generator=g), 0)
    q = torch.softmax(2 * torch.randn(40, generator=g), 0)
    kept = torch.minimum(p, q)
    bug = kept + (1 - kept.sum()) * p
    for residual, law in ((True, p), (False, bug)):
        draws = ns["speculate"](p, q, residual)(200_000, torch.Generator().manual_seed(1))
        freq = torch.bincount(draws, minlength=40) / 200_000
        assert 0.5 * (freq - law).abs().sum() < 0.01
    assert 0.5 * (bug - p).abs().sum() > 0.05


def test_golden_file_is_latencys_and_its_check_passes_within_tolerance():
    golden = json.loads((HERE / "golden/latency.json").read_text())
    assert weights_digest(latency_model()) == golden["weights"]
    assert len(golden["prompts"]) == 4 and len(golden["logits"][0]) == 528
    out = subprocess.run([sys.executable, str(STEPS / "s04_other_kernels.py"), "--child"], capture_output=True,
                         text=True, check=True, timeout=300).stdout
    *_, diff = json.loads(out)
    assert diff <= 1e-5


def test_proof_accepts_an_honest_cached_server_and_rejects_other_weights():
    model = latency_model()
    ns = functions("s11_remote.py", {"serve", "check"},
                   {"torch": torch, "KVCache": KVCache, "forward_cached": forward_cached, "SPECIALS": SPECIALS,
                    "model": model, "EVERY": 16, "K": 8, "TOL": 1e-4})
    ids = torch.arange(16)[None] * 7 % 512
    same, diff = ns["check"](*ns["serve"](model, ids, n=40))
    assert same and diff <= 1e-4
    same, diff = ns["check"](*ns["serve"](quantised_copy(model, 4, axis=0), ids, n=40))
    assert not (same and diff <= 1e-4)


def test_the_flipped_bit_is_the_one_the_prose_names():
    ns = functions("s10_probes.py", {"flip"}, {"struct": __import__("struct")})
    x = 0.5471727252006531
    assert ns["flip"](x, 22) == pytest.approx(0.7971727252006531) and ns["flip"](ns["flip"](x, 22), 22) == x


@pytest.mark.reference
def test_tolerance_sits_between_correct_paths_and_real_changes():
    lines = (HERE / "outputs/s02_tolerance.txt").read_text(encoding="utf8").splitlines()[2:]
    worst = {line[:28].strip(): float(line[29:62]) for line in lines}
    correct = ["float32, one forward", "cached, one token a call", "cached, 16 tokens a call"]
    assert max(worst[k] for k in correct) < 1e-4 < min(v for k, v in worst.items() if k not in correct)
