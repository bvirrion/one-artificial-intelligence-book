"""Needle tests (Book 5 ch. 21): a one-symbol code planted in a window of the corpus and asked for at its end.

A needle window is T + 1 tokens of the corpus with two sentences written over it: the needle, " The code is #@.",
somewhere inside, and the question, the same words up to the code, at the end. The code is one of four symbols that
the corpus never or almost never uses, so the needle is the only place in the window that holds one. A model that
reads the needle copies the code; one that does not can only guess, one time in four. Nothing in it comes from a
person.

A model learns to read the needle only if it trains on needle windows; and since the code is one token in T, the
training loss adds the loss of that one token to the loss of the window (needle_loss), so the token that needs the
context counts as much as all the others together.

    docs = make_needle_docs(corpus, T=128, n=200, seed=1)
    needle_recall(model, docs)          # the share of codes predicted right, 0.25 by chance
    needle_loss(model(docs.x), docs)    # what a training step minimises
"""
from typing import NamedTuple

import torch
import torch.nn.functional as F

SYMBOLS = "@&~`"  # 0, 0, 0 and 2 times in the 4.1 million tokens of the base corpus


class Needles(NamedTuple):
    x: torch.Tensor  # (n, T) inputs
    y: torch.Tensor  # (n, T) targets, one token later; the code is y[:, -2], the question's last input x[:, -2]
    answers: torch.Tensor  # (n,) the code, as a token id
    where: torch.Tensor  # (n,) position in x of the needle's first token
    back: torch.Tensor  # (n,) how far back from the question's last token the needle's code lies


def sentence(tok, code=None) -> list[int]:
    """The needle's tokens, " The code is #@.", or with code=None the words before the code."""
    head = tok.encode(" The code is #")
    if code is None:
        return head
    return head + tok.encode(SYMBOLS[int(code)]) + tok.encode(".")


def make_needle_docs(corpus, T, n, seed, split="val", depth=None) -> Needles:
    """n needle windows of T tokens from corpus.<split>, drawn with their own generator.

    depth=None puts the needle anywhere before the question; a number from 0 to 1 puts it at that fraction of the
    room left, 0 the start of the window and 1 just before the question.
    """
    tok, data = corpus.tok, getattr(corpus, split)
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(len(SYMBOLS), (n,), generator=g)
    starts = torch.randint(len(data) - T - 1, (n,), generator=g)
    size = len(sentence(tok, 0))
    room = T + 1 - 2 * size  # positions where the needle can start without touching the question
    if room < 1:
        raise ValueError(f"T={T} has no room for a needle of {size} tokens and a question")
    if depth is None:
        where = torch.randint(room, (n,), generator=g)
    else:
        where = torch.full((n,), round(depth * (room - 1)))
    seqs = []
    for s, code, p in zip(starts.tolist(), codes.tolist(), where.tolist(), strict=True):
        seq = data[s : s + T + 1].clone()
        needle = torch.tensor(sentence(tok, code))
        seq[p : p + size] = needle
        seq[-size:] = needle  # the question carries the answer as its target
        seqs.append(seq)
    seqs = torch.stack(seqs)
    code_at = where + size - 2  # the needle's code, as an input position
    return Needles(seqs[:, :-1], seqs[:, 1:], seqs[:, -2], where, (T - 2) - code_at)


@torch.no_grad()
def hits(model, docs: Needles, batch_size=32) -> torch.Tensor:
    """(n,) booleans: the code predicted right, as the most likely token after the question."""
    model.eval()
    out = []
    for i in range(0, len(docs.x), batch_size):
        out.append(model(docs.x[i : i + batch_size])[:, -2].argmax(-1) == docs.answers[i : i + batch_size])
    return torch.cat(out)


def needle_recall(model, docs: Needles, batch_size=32) -> float:
    """The share of planted codes the model predicts right: 0.25 by chance, 1 when it reads the needle."""
    return hits(model, docs, batch_size).float().mean().item()


def needle_loss(logits, docs: Needles) -> torch.Tensor:
    """The window's next-token loss plus the loss of the code after the question: logits (n, T, vocab)."""
    return F.cross_entropy(logits.flatten(0, 1), docs.y.flatten()) + F.cross_entropy(logits[:, -2], docs.answers)
