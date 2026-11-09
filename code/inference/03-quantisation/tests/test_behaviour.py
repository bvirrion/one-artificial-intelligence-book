"""What chapter 3 claims, on an untrained model of the base model's shape and on the C++ step: this is what CI checks."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from lab.base_model import BASE, full_loss
from lab.gpt import GPT

HERE = Path(__file__).resolve().parents[1]
STEPS, EXERCISES = HERE / "steps", HERE / "exercises"
DROP = ("model, tok = base_model()", 'val = load_corpus("base").val[:65_537]',
        'calibration = load_corpus("base").train[:32 * 128].view(32, 128)', 'corpus = load_corpus("base")',
        "val = corpus.val[:65_537]", "calibration = corpus.train[:32 * 128].view(32, 128)")


def load(path, cut=None, **given):
    """The file's definitions, up to `cut`, with the cached model and the corpus replaced by `given`."""
    src = path.read_text(encoding="utf8")
    src = src.split(cut)[0] if cut else src
    for line in DROP:
        src = src.replace(line, "")
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(path.stem, loader=None))
    module.__dict__.update(given)
    exec(src, module.__dict__)
    return module


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(BASE).eval()


@pytest.fixture(scope="module")
def tokens():
    return torch.randint(512, (8 * 128 + 1,), generator=torch.Generator().manual_seed(3))


def test_the_hand_computed_round_trip(capsys):
    load(STEPS / "s01_one_number.py")
    out = capsys.readouterr().out
    assert "q [-71, 17, 127]" in out and "zero 91, q [0, 113, 255]" in out


def test_the_tensor_error_shrinks_with_every_bit(model):
    m = load(STEPS / "s02_tensor.py", "\n\nprint(", model=model)
    w = model.blocks[0].attention.query.weight.detach()
    errors = [((s * q - w).norm() / w.norm()).item() for q, s in (m.quantise(w, b) for b in (8, 6, 4, 3, 2))]
    assert errors == sorted(errors) and errors[0] < 0.02


def test_good_calibration_costs_little_and_a_single_token_clips(model, tokens):
    m = load(STEPS / "s07_bad_calibration.py", '\n\nprint(f"float', model=model, tok=None)
    wide = m.observe(m.layers, tokens[:1024].view(8, 128))
    narrow = m.observe(m.layers, tokens[:1][None])
    assert len(wide) == 25
    tol = 1e-5  # the one token is the first of the wide set, computed in another batch shape
    assert all(wide[layer][0] <= narrow[layer][0] + tol and narrow[layer][1] <= wide[layer][1] + tol for layer in m.layers)
    assert sum(narrow[layer][1] - narrow[layer][0] for layer in m.layers) < sum(
        wide[layer][1] - wide[layer][0] for layer in m.layers)
    plain = full_loss(model, tokens)
    hooks = [m.quantise_input(layer, *wide[layer]) for layer in m.layers]
    rounded = full_loss(model, tokens)
    for hook in hooks:
        hook.remove()
    assert abs(rounded - plain) < 0.01 and full_loss(model, tokens) == plain


def test_the_integer_matrix_product_matches_float(model):
    m = load(STEPS / "s09_int_matmul.py", "\n\nprint(", model=model,
             tok=type("Tok", (), {"encode": staticmethod(lambda s: list(range(20)))}))
    assert m.acc.dtype == torch.int64 and ((m.y_int - m.y).norm() / m.y.norm()).item() < 0.02


def test_the_quantised_cache_at_32_bits_is_the_plain_model(model, tokens):
    val = torch.cat([tokens] * 64)[: 512 * 128 + 1]
    m = load(STEPS / "s14_quant_kv.py", "\n\nd, heads, layers", model=model, val=val)
    assert m.cached_loss(32) == pytest.approx(full_loss(model, val), abs=1e-4)
    assert m.cached_loss(8) == pytest.approx(full_loss(model, val), abs=0.01)
    t = torch.randn(1, 4, 3, 32)
    assert torch.equal(m.stored(t, 32), t) and not torch.equal(m.stored(t, 4), t)


def test_gptq_lowers_the_output_error_against_round_to_nearest():
    m = load(EXERCISES / "gptq_small.py", "\n\ndef layer_error", model=GPT(BASE).eval(),
             calibration=torch.zeros(1, 1, dtype=torch.long))
    g = torch.Generator().manual_seed(1)
    x = torch.randn(512, 64, generator=g) @ torch.randn(64, 64, generator=g)  # correlated inputs
    w = torch.randn(32, 64, generator=g)
    rtn = (x @ (m.rtn(w, 3)[0] - w).T).norm()
    gptq = (x @ (m.gptq(w, x, 3) - w).T).norm()
    assert gptq < 0.8 * rtn


@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler")
def test_the_int16_accumulator_wraps_without_a_signal(tmp_path):
    exe = tmp_path / "int8"
    built = subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-o", str(exe),
                            str(STEPS / "s12_cpp_int8.cpp")], capture_output=True, text=True, check=True)
    assert built.stderr == ""  # no warning
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    assert "row 0: int32 sum 25802, int16 sum 25802" in out
    assert "int16 sums wrong in 315 of 512 rows; largest |sum| 204625" in out
