"""Chapter 28's project: long documents with a needle near the start, the designs that read them, and the task's
own checks. Every design is chapter 21's model, the lab's GPT at d = 64, h = 4, N = 2 with rotary positions:

full      attention over the whole document (ch. 7, 21)
window    each position reads the 64 positions up to its own (ch. 16, 21)
sparse    the window, plus the last 8 positions of every block of 64 (ch. 21)
ssm       chapter 17's diagonal state space in place of attention, in both blocks
retrieve  a short model, T = 128, reading the chunk that word vectors find closest to the question (ch. 5)

The truncation baseline is the short model on the last 128 tokens of each document.
"""
import importlib.util

import numpy as np
import torch
from lab.gpt import init_weights
from lab.needle import SYMBOLS, Needles, sentence
from lab.retrieval import embed_paragraphs
from lab.runcache import ROOT

DESIGNS = ("full", "window", "sparse", "ssm")
NEAR = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25)  # the needle's depth: in the first quarter of the room


def chapter_module(chapter, name):
    """An earlier chapter's exercise module, loaded by its path."""
    path = ROOT / "code" / "language-models" / chapter / "exercises" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"lm_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


longctx = chapter_module("21-long-context", "longctx")
mixers = chapter_module("17-attention-alternatives", "mixers")


def build(design, T):
    """A design's model for documents of up to T tokens."""
    if design != "ssm":
        return longctx.build(design, T)
    model = longctx.build("full", T)
    for block in model.blocks:
        block.attention = mixers.SSM(model.cfg.d)
        block.attention.apply(init_weights)
    return model


def documents(corpus, L, n, seed, split="val", near=NEAR) -> Needles:
    """n needle documents of L tokens, the needle near the start: n / len(near) at each depth."""
    from lab.needle import make_needle_docs

    parts = [make_needle_docs(corpus, L, n // len(near), seed=seed * 100 + i, split=split, depth=d)
             for i, d in enumerate(near)]
    return Needles(*(torch.cat(field) for field in zip(*parts, strict=True)))


def sequences(docs):
    """Each document as L + 1 tokens: inputs and the last target."""
    return torch.cat([docs.x, docs.y[:, -1:]], 1)


def rebuild(seqs, docs, where):
    return Needles(seqs[:, :-1], seqs[:, 1:], docs.answers, where, docs.back)


def last(docs, T) -> Needles:
    """The last T tokens of each document: what a model with a window of T is given."""
    seqs = sequences(docs)[:, -(T + 1) :]
    return rebuild(seqs, docs, docs.where - (docs.x.shape[1] - T))


def leak(docs, tok, back=64) -> Needles:
    """The needle written a second time, `back` tokens before the question: inside any window of 128."""
    seqs, size = sequences(docs).clone(), len(sentence(tok, 0))
    codes = {tok.encode(s)[0]: c for c, s in enumerate(SYMBOLS)}
    at = seqs.shape[1] - size - back
    for i, a in enumerate(docs.answers.tolist()):
        seqs[i, at : at + size] = torch.tensor(sentence(tok, codes[a]))
    return rebuild(seqs, docs, docs.where)


def check(docs, reach=128) -> list[str]:
    """The task's own tests. The answer must appear exactly once in what the model reads before it answers, and not
    within the last `reach` tokens: otherwise the document was cut, or the answer leaks."""
    seen = docs.x[:, :-1] == docs.answers[:, None]  # x[:, -1] is the code itself, read after the answer
    n, problems = len(seen), []
    for found, what in ((seen.sum(1) == 0, "needle lost"), (seen.sum(1) > 1, "answer twice"),
                        (seen[:, -reach:].any(1), f"answer in the last {reach} tokens")):
        if found.any():
            problems.append(f"{what} in {int(found.sum())} of {n} documents")
    return problems


def chunks(docs, tok, size=64, stride=32):
    """Overlapping chunks of each document before its question: (n, k, size) ids, and their texts."""
    room = docs.x.shape[1] - len(sentence(tok, 0))
    starts = range(0, room - size + 1, stride)
    ids = torch.stack([docs.x[:, s : s + size] for s in starts], 1)
    return ids, [[tok.decode(c) for c in row.tolist()] for row in ids]


def retrieve(docs, tok, vectors, T=128, size=64) -> tuple[Needles, np.ndarray]:
    """For each document, the chunk closest to the question by word vectors, then the document's last T - size
    tokens: a window of T for the short model. Also which chunk held the needle."""
    ids, texts = chunks(docs, tok, size)
    query = embed_paragraphs([tok.decode(sentence(tok))], vectors)[0]
    best = np.array([np.argmax(embed_paragraphs(row, vectors) @ query) for row in texts])
    picked = ids[torch.arange(len(best)), torch.from_numpy(best)]
    seqs = torch.cat([picked, sequences(docs)[:, -(T - size + 1) :]], 1)
    return rebuild(seqs, docs, docs.where), best
