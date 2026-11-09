"""What chapter 4 claims, on an untrained model of the base model's shape and on the C++ step: this is what CI checks."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from lab.base_model import BASE, full_loss
from lab.gpt import GPT, GPTConfig

STEPS = Path(__file__).resolve().parents[1] / "steps"
DROP = ("model, tok = base_model()", 'val = load_corpus("base").val[:65_537]  # 512 windows of 128, as in chapter 3',
        'corpus = load_corpus("base")', "val = corpus.val[:65_537]  # 512 windows of 128, as in chapter 3",
        "val = corpus.val[:32_769]")


def load(step, cut, **given):
    """The step's definitions, up to `cut`, with the cached model and the corpus replaced by `given`."""
    src = (STEPS / step).read_text(encoding="utf8").split(cut)[0]
    for line in DROP:
        src = src.replace(line, "")
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    module.__dict__.update(given)
    exec(src, module.__dict__)
    return module


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(BASE).eval()


@pytest.fixture(scope="module")
def tokens():
    return torch.randint(512, (4 * 128 + 1,), generator=torch.Generator().manual_seed(3))


def test_global_magnitude_pruning_zeros_the_share_asked(model):
    m = load("s02_prune_once.py", '\n\nprint("sparsity', model=model)
    for sparsity in (0.0, 0.3, 0.9):
        pruned, masks = m.prune(model, sparsity)
        assert m.zeros(pruned) == pytest.approx(sparsity, abs=1e-5)
        assert all(torch.equal(p == 0, ~masks[n]) for n, p in pruned.named_parameters() if n in masks)
    assert m.zeros(model) == 0


def test_the_mask_holds_only_when_reapplied(model, tokens):
    corpus = type("Corpus", (), {"train": tokens})
    kept = load("s04_finetune.py", "\n\ntorch.set_num_threads", model=model, corpus=corpus)
    lost = load("s05_mask_lost.py", "\n\ntorch.set_num_threads", model=model, corpus=corpus)
    a, masks = kept.prune(model, 0.5)
    kept.finetune(a, masks, steps=3)
    b, masks = lost.prune(model, 0.5)
    lost.finetune(b, masks, steps=3)
    assert kept.zeros(a) == pytest.approx(0.5, abs=1e-5) and lost.zeros(b) < 0.1


def test_removing_units_shrinks_both_matrices(model, tokens):
    m = load("s07_structured.py", "\n\ntorch.set_num_threads", model=model)
    small = m.remove_units(model, 0.25)
    assert small.blocks[0].feed_forward[0].weight.shape == (384, 128)
    assert small.blocks[0].feed_forward[2].weight.shape == (128, 384)
    assert sum(p.numel() for p in small.parameters()) == 811_264
    assert torch.equal(m.remove_units(model, 0.0)(tokens[None, :128]), model(tokens[None, :128]))


def test_forgetting_the_second_matrix_crashes(model, tokens):
    m = load("s08_forgot_resize.py", "\n\nsmall =", model=model)
    with pytest.raises(RuntimeError, match="mat1 and mat2 shapes cannot be multiplied"):
        m.remove_units(model, 0.25)(tokens[None, :128])


def test_masking_heads(model, tokens):
    m = load("s09_heads.py", "\n\nbase = full_loss", model=model, val=tokens)
    assert m.loss_without([]) == full_loss(model, tokens)
    assert m.loss_without([(1, 2)]) != full_loss(model, tokens)
    assert not model.blocks[1].attention.out._forward_pre_hooks  # every hook removed


def test_the_ticket_keeps_its_mask(tokens):
    m = load("s13_ticket.py", "\n\ntorch.set_num_threads", corpus=type("Corpus", (), {"train": tokens}), val=tokens)
    torch.manual_seed(1)
    net = GPT(GPTConfig(528, 32, 2, 1, 32))
    masks = {n: torch.rand(p.shape) > 0.8 for n, p in m.matrices(net)}
    ticket = m.masked(net, masks)
    m.train(ticket, masks, steps=3)
    assert all(torch.equal(p != 0, masks[n] & (p != 0)) for n, p in m.matrices(ticket))
    assert sum(p.numel() for p in net.parameters()) == 47_456


@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler")
def test_the_csr_sizes(tmp_path):
    exe = tmp_path / "csr"
    subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-o", str(exe), str(STEPS / "s10_csr.cpp")],
                   check=True, capture_output=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    sizes = [int(line.split()[-1]) for line in out.splitlines()[1:]]
    assert sizes[0] == 512 * 128 * 8 + 513 * 4 and sizes == sorted(sizes, reverse=True) and len(sizes) == 6
