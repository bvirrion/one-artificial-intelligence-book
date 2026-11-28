"""Tokeniser mechanics behind the answers of Book 21, chapter 1: a byte-level BPE trained on a fixed paragraph of our
own, pretokenisers, digit grouping, a padding collator, and the rank order of appended merges."""
import re

import numpy as np
from lab.tokenizer import Tokenizer, train

# Our own text, written for this chapter. "average" is frequent on purpose: the question is what a prompt that stops
# inside it looks like to a model trained on this encoding.
PARAGRAPH = (
    "The average of a list is its sum divided by its length. To compute the average of the scores, add the scores "
    "and divide by their number. A running average keeps the sum so far and the count so far, and its average is "
    "always the sum over the count. The weighted average gives each score a weight, and the moving average forgets "
    "old scores. We print the average, the minimum and the maximum of every column, and the average again after "
    "each update, so the reader can check that the average never leaves the range of the scores. "
) * 4

VOCAB = 256 + 64


def paragraph_tokenizer() -> Tokenizer:
    return Tokenizer(train(PARAGRAPH, VOCAB))


def contains(seq: list[int], sub: list[int]) -> int:
    """How many times `sub` appears as a contiguous run of `seq`."""
    n = len(sub)
    return sum(seq[i : i + n] == sub for i in range(len(seq) - n + 1))


# A pretokeniser in the style of the byte-level ones: letters, digits and other symbols each with an optional space in
# front, then whitespace that is not followed by a non-space, then any whitespace.
WITH_LOOKAHEAD = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
WITHOUT_LOOKAHEAD = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def group_digits(s: str, from_right: bool) -> list[str]:
    """Cut a run of digits into groups of three, from the left or from the right."""
    if not from_right:
        return [s[i : i + 3] for i in range(0, len(s), 3)]
    head = len(s) % 3
    return ([s[:head]] if head else []) + [s[i : i + 3] for i in range(head, len(s), 3)]


def place_of_groups(s: str, from_right: bool) -> list[int]:
    """The power of ten of the last digit of each group: the place value a group's token stands for."""
    out, used = [], 0
    for g in group_digits(s, from_right):
        used += len(g)
        out.append(len(s) - used)
    return out


def collate(answers: list[list[int]], eos: int, pad: int, mask_by: str) -> np.ndarray:
    """Labels of a padded batch: each answer ends in `eos`; -100 marks positions left out of the loss.

    mask_by="id": mask every label equal to the padding id (the bug when pad == eos);
    mask_by="length": mask only the positions after each answer's real end."""
    width = max(len(a) for a in answers)
    labels = np.full((len(answers), width), pad)
    for i, a in enumerate(answers):
        labels[i, : len(a)] = a
    if mask_by == "id":
        return np.where(labels == pad, -100, labels)
    lengths = np.array([len(a) for a in answers])
    return np.where(np.arange(width)[None, :] >= lengths[:, None], -100, labels)


def word_pieces(text: str) -> list[str]:
    """Words of any script, in the style of a pretokeniser that splits on non-letters."""
    return re.findall(r"[^\W\d_]+", text)


def distinct_pieces(n_words: int, lexicon: int, per_sentence: int, spaces: bool, seed: int = 0) -> int:
    """Distinct pieces a pretokeniser sees in a synthetic language: Zipf words, sentences of `per_sentence` words,
    written with or without spaces between words."""
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, lexicon + 1)
    words = rng.choice(lexicon, size=n_words, p=p / p.sum())
    if spaces:
        return len(set(words.tolist()))
    sentences = words[: n_words - n_words % per_sentence].reshape(-1, per_sentence)
    return len({tuple(s) for s in sentences.tolist()})


def zipf_counts(vocab: int, tokens: float) -> np.ndarray:
    """Expected count of each rank when token frequencies follow Zipf's law with exponent 1."""
    r = np.arange(1, vocab + 1)
    return tokens / (r * (1.0 / r).sum())


def zipf_sample_rare(vocab: int, tokens: int, below: int, seed: int = 0) -> int:
    """Seeded multinomial draw: how many ranks occur fewer than `below` times."""
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, vocab + 1)
    counts = rng.multinomial(tokens, p / p.sum())
    return int((counts < below).sum())


def encode_with_appended(word: str, merges: list[tuple[int, int]], extra: list[tuple[int, int]]) -> list[int]:
    """Encode `word` after appending `extra` merges at the lowest ranks, as when adding tokens to a frozen table."""
    return Tokenizer(merges + extra)._encode_piece(word)
