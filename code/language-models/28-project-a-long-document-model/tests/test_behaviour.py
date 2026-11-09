"""What the project claims, and each check rejecting a broken version: documents put the needle near the start and
pass the task's checks, while a cut document, a needle written twice and an answer in the question each fail them;
last() keeps the question and drops the needle; leak() writes the same code again; the retrieval chunks hold every
needle whole in at least one chunk, and the retrieval window ends with the document's own question; every design is
causal (mutant: attention without its mask); a training step over the memory limit fails inside its own process."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from lab.checks import assert_causal
from lab.corpus import load_corpus
from lab.needle import sentence

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from project import DESIGNS, build, check, chunks, documents, last, leak  # noqa: E402


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def test_documents_and_their_checks(corpus):
    docs = documents(corpus, 512, 60, seed=3)
    assert docs.x.shape == (60, 512) and check(docs) == []
    assert int(docs.back.min()) > 128 and int(docs.where.max()) < 512 // 4
    assert check(last(docs, 128)) == ["needle lost in 60 of 60 documents"]
    assert "answer twice in 60 of 60 documents" in check(leak(docs, corpus.tok))
    asked = docs.x.clone()
    asked[:, -5] = docs.answers
    assert "answer in the last 128 tokens in 60 of 60 documents" in check(docs._replace(x=asked))


def test_last_and_leak(corpus):
    docs = documents(corpus, 256, 12, seed=4)
    cut = last(docs, 128)
    assert torch.equal(cut.x, docs.x[:, -128:]) and torch.equal(cut.y, docs.y[:, -128:])
    leaky = leak(docs, corpus.tok, back=64)
    size = len(sentence(corpus.tok, 0))
    at = 257 - size - 64
    assert torch.equal(leaky.x[:, at + size - 2], docs.answers)  # the same code, written again
    assert torch.equal(leaky.x[:, :at], docs.x[:, :at])


def test_chunks_hold_every_needle_whole(corpus):
    tok = corpus.tok
    docs = documents(corpus, 512, 60, seed=5, near=(0.0, 0.1, 0.2, 0.3, 0.6, 0.9))
    ids, texts = chunks(docs, tok)
    needle = len(sentence(tok, 0))
    starts = torch.arange(ids.shape[1]) * 32
    whole = (starts[None] <= docs.where[:, None]) & (docs.where[:, None] + needle <= starts[None] + 64)
    assert whole.any(1).all()
    assert len(texts) == 60 and len(texts[0]) == ids.shape[1]


@pytest.mark.parametrize("design", DESIGNS)
def test_every_design_is_causal(design):
    torch.manual_seed(0)
    assert_causal(build(design, 128).eval(), 528, length=128)


def test_attention_without_its_mask_is_caught():
    torch.manual_seed(0)
    model = build("full", 128).eval()
    for block in model.blocks:
        block.attention.blocked.zero_()  # mutant: nothing blocked
    with pytest.raises(AssertionError):
        assert_causal(model, 528, length=128)


def test_memory_limit_is_the_step_s_own():
    command = [sys.executable, str(HERE / "exercises" / "memory.py"), "full", "512", "16", "64"]
    out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    assert "allocation failed" in out
