"""The running project's corpus (Book 5 ch. 13), made by data/language-models/make_base_corpus.py.

A document is a chapter of a One Course book, in the order of the index file. Every tenth chapter of each domain is
held out whole for validation. The frozen sample of lab.data stays as it is, for the chapters that use it.
"""
import lzma
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import torch

from lab.chat import ChatTokenizer, load_tokenizer
from lab.trainer import split, windows

DATA = Path(__file__).resolve().parents[2] / "data" / "language-models"
LANGUAGES = ["en", "fr", "nl", "es", "pt", "id", "hi", "ar"]


class Span(NamedTuple):
    """A document's tokens: Corpus.train[start:end] or Corpus.val[start:end], as `split` says."""
    domain: str
    doc_id: str
    split: str
    start: int
    end: int


@dataclass
class Corpus:
    tok: ChatTokenizer
    train: torch.Tensor
    val: torch.Tensor
    domains: list[Span] = field(default_factory=list)


def _index() -> list[tuple[str, str, str, int]]:
    rows = (DATA / "one_course_corpus.index.tsv").read_text(encoding="utf8").splitlines()[1:]
    return [(d, doc, s, int(chars)) for d, doc, s, chars in (row.split("\t") for row in rows)]


def load_text(name: str = "base") -> str:
    """The raw text of "base" (the wide corpus), "sample" (the frozen sample) or "code" (Python)."""
    if name == "sample":
        return (DATA / "one_course_sample.txt").read_text(encoding="utf8")
    file = {"base": "one_course_corpus.txt.xz", "code": "code_sample.txt.xz"}[name]
    return lzma.decompress((DATA / file).read_bytes()).decode("utf8")


def load_documents(name: str = "base", split: str | None = None) -> list[tuple[str, str, str]]:
    """(domain, doc_id, text) for every document of the base corpus, or only those of split "train" or "val"."""
    if name != "base":
        raise ValueError("only the base corpus has documents")
    text, documents, at = load_text(name), [], 0
    for domain, doc_id, where, chars in _index():
        if split in (None, where):
            documents.append((domain, doc_id, text[at : at + chars]))
        at += chars
    return documents


def load_language(lang: str) -> str:
    """The same paragraphs of physics and biology in each of LANGUAGES, in the same order, split by blank lines."""
    return lzma.decompress((DATA / "languages" / f"{lang}.txt.xz").read_bytes()).decode("utf8")


def load_corpus(name: str = "base") -> Corpus:
    """Tokenise a corpus. "sample" is the frozen sample, cut as lab.trainer.split cuts it, with no document spans."""
    tok = load_tokenizer()
    if name == "sample":
        return Corpus(tok, *split(torch.tensor(tok.encode(load_text(name)))))
    text, at = load_text(name), 0
    ids: dict[str, list[int]] = {"train": [], "val": []}
    spans = []
    for domain, doc_id, where, chars in _index():
        start = len(ids[where])
        ids[where] += tok.encode(text[at : at + chars])
        spans.append(Span(domain, doc_id, where, start, len(ids[where])))
        at += chars
    return Corpus(tok, torch.tensor(ids["train"]), torch.tensor(ids["val"]), spans)


def batch(data: torch.Tensor, block_size: int, batch_size: int, generator: torch.Generator):
    """Random windows and their targets, one token later. Exactly one draw from generator."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    return windows(data, starts, block_size)
