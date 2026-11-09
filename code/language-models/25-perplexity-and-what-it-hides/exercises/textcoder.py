"""A model drives the coder: one held-out chapter, its token count in a 4-byte header, the
first token at a uniform 1/528, then windows of T tokens side by side, as full_loss reads
them.
Two ways to get the probabilities: one code path (a zero-padded window of T, for the encoder
and the decoder alike) and the naive pair (all windows in one batch to encode, the growing
prefix to decode), whose floats differ in their last bits."""
import numpy as np
import torch
from coder import Decoder, Encoder, from_bytes, quantise, to_bytes
from lab.corpus import load_corpus

CHAPTER = "biology/bachelor-3/14-microbiomes"
UNIFORM = quantise(np.full(528, 1 / 528))


def chapter(doc=CHAPTER):
    """(text, ids) of a validation document."""
    corpus = load_corpus()
    span = next(s for s in corpus.domains if s.doc_id == doc)
    ids = corpus.val[span.start : span.end]
    return corpus.tok.decode(ids.tolist()), ids


@torch.no_grad()
def padded(model, window):
    """One code path: the window zero-padded to T; row t depends only on tokens up to t."""
    T = model.cfg.block_size
    x = torch.zeros(1, T, dtype=torch.long)
    x[0, : len(window)] = window
    return model(x)[0, : len(window)].double().softmax(-1).numpy()


@torch.no_grad()
def batched(model, ids):
    """The naive encoder's probabilities: every full window in one batch, then the rest."""
    T = model.cfg.block_size
    n = (len(ids) - 1) // T
    rows = [model(ids[: n * T].view(n, T)).flatten(0, 1)] if n else []
    if n * T < len(ids) - 1:
        rows.append(model(ids[n * T : len(ids) - 1][None])[0])
    return torch.cat(rows).double().softmax(-1).numpy()


@torch.no_grad()
def growing(model, prefix):
    """The naive decoder's probabilities for the next token: the window decoded so far."""
    return model(prefix[None])[0, -1].double().softmax(-1).numpy()


def predictions(model, ids, naive=False):
    """(probabilities, target) for every token after the first, window by window."""
    T = model.cfg.block_size
    probs = batched(model, ids) if naive else None
    for start in range(0, len(ids) - 1, T):
        window = ids[start : min(start + T, len(ids) - 1)]
        rows = probs[start : start + len(window)] if naive else padded(model, window)
        yield from zip(rows, ids[start + 1 : start + 1 + len(window)].tolist(), strict=True)


def encode(model, ids, naive=False):
    enc = Encoder()
    enc.encode(UNIFORM, int(ids[0]))
    for p, target in predictions(model, ids, naive):
        enc.encode(quantise(p), target)
    return len(ids).to_bytes(4, "big") + to_bytes(enc.finish())


def decode(model, data, naive=False, limit=None):
    """Decode data, or its first limit tokens."""
    T, n = model.cfg.block_size, int.from_bytes(data[:4], "big")
    dec = Decoder(from_bytes(data[4:]))
    ids = [dec.decode(UNIFORM)]
    while len(ids) < min(n, limit or n):
        start = (len(ids) - 1) // T * T
        window = torch.tensor(ids[start:])
        p = growing(model, window) if naive else padded(model, window)[-1]
        ids.append(dec.decode(quantise(p)))
    return ids


def bound_bits(model, ids):
    """The length the coder aims at: minus log2 of each token's quantised share."""
    bits = np.log2(528)
    for p, target in predictions(model, ids):
        cum = quantise(p)
        bits -= np.log2((cum[target + 1] - cum[target]) / cum[-1])
    return float(bits)
