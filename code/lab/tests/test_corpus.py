"""lab.corpus: the committed files, the split, the spans and the batches."""
import hashlib
import re

import pytest
import torch
from lab.corpus import LANGUAGES, Corpus, batch, load_corpus, load_documents, load_language, load_text
from lab.data import load_sample
from lab.trainer import split

BASE_SHA256 = "22d6cb7e369d0a9f"


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def test_the_text_is_the_frozen_one():
    text = load_text()
    assert hashlib.sha256(text.encode("utf8")).hexdigest()[:16] == BASE_SHA256
    assert text.isascii()


def test_no_address_and_no_markup_left():
    text = load_text()
    assert not re.search(r"[\w.-]+@[\w-]+\.[a-z]{2}", text)
    assert "\\begin{" not in text and "\\omterm" not in text and "%%" not in text


def test_sizes(corpus):
    assert len(corpus.train) + len(corpus.val) == 4_116_302
    assert corpus.tok.vocab_size == 528
    assert corpus.train.max() < 512 and corpus.val.max() < 512, "the corpus never holds a special token"


def test_spans_cover_each_split_in_order(corpus):
    for name, data in [("train", corpus.train), ("val", corpus.val)]:
        at = 0
        for s in (s for s in corpus.domains if s.split == name):
            assert s.start == at and s.end > s.start
            at = s.end
        assert at == len(data)


def test_a_span_decodes_to_its_document(corpus):
    documents = {doc_id: text for _, doc_id, text in load_documents()}
    for s in corpus.domains[::97]:
        data = getattr(corpus, s.split)
        assert corpus.tok.decode(data[s.start : s.end].tolist()) == documents[s.doc_id]


def test_encoding_documents_apart_equals_encoding_them_together(corpus):
    texts = [d[2] for d in load_documents()[100:104]]
    apart = [i for text in texts for i in corpus.tok.encode(text)]
    assert apart == corpus.tok.encode("".join(texts))


def test_about_a_tenth_of_each_domain_is_held_out_whole(corpus):
    assert len({s.doc_id for s in corpus.domains}) == len(corpus.domains), "a document appears once, on one side"
    for domain in {s.domain for s in corpus.domains}:
        spans = [s for s in corpus.domains if s.domain == domain]
        val = sum(s.split == "val" for s in spans)
        assert 0.08 < val / len(spans) < 0.12


def test_load_documents_partitions_the_text():
    all_docs = load_documents()
    train, val = load_documents(split="train"), load_documents(split="val")
    assert len(all_docs) == len(train) + len(val) == 1353
    assert {d[1] for d in train}.isdisjoint(d[1] for d in val)
    assert "".join(d[2] for d in all_docs) == load_text()
    assert {d[0] for d in all_docs} == {"math", "physics", "biology", "chemistry", "earth", "quant"}


def test_no_paragraph_is_on_both_sides():
    def paragraphs(documents):
        return {p for d in documents for p in d[2].split("\n\n") if p}

    assert paragraphs(load_documents(split="train")).isdisjoint(paragraphs(load_documents(split="val")))


def test_batch_targets_are_shifted_by_one():
    data = torch.arange(1000)
    x, y = batch(data, 8, 4, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_batch_is_one_draw():
    data = torch.arange(1000)
    g, h = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    x, _ = batch(data, 8, 4, g)
    assert torch.equal(x[:, 0], torch.randint(1000 - 8 - 1, (4,), generator=h))
    assert torch.equal(g.get_state(), h.get_state())


def test_batch_never_runs_off_the_end():
    data = torch.arange(10)
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        x, y = batch(data, 8, 2, g)
        assert y.max() <= 9


def test_sample_corpus_is_the_frozen_sample():
    _, tokens = load_sample()
    sample = load_corpus("sample")
    train, val = split(tokens)
    assert torch.equal(sample.train, train) and torch.equal(sample.val, val)
    assert isinstance(sample, Corpus) and sample.domains == []


def test_languages_are_aligned_paragraph_by_paragraph():
    samples = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
    assert LANGUAGES == ["en", "fr", "nl", "es", "pt", "id", "hi", "ar"]
    assert len({len(p) for p in samples.values()}) == 1
    # A formula written the same way in every edition lands in the same paragraph.
    english = samples["en"]
    assert sum("$" in p for p in english) > 100
    for lang, paragraphs in samples.items():
        same = sum(("$" in a) == ("$" in b) for a, b in zip(english, paragraphs, strict=True))
        assert same / len(english) > 0.9, lang


def test_language_scripts_and_sizes():
    for lang in LANGUAGES:
        assert 180_000 < len(load_language(lang).encode("utf8")) < 520_000
    assert sum(ord(c) > 0x900 and ord(c) < 0x980 for c in load_language("hi")) > 50_000
    assert sum(ord(c) > 0x600 and ord(c) < 0x700 for c in load_language("ar")) > 50_000


def test_code_sample_is_python():
    code = load_text("code")
    assert code.isascii() and len(code) > 1_000_000 and "def " in code
    assert not re.search(r"[\w.-]+@[\w-]+\.[a-z]{2}", code)
