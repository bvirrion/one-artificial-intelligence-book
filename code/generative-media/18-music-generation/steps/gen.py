"""Sampling from chapter 18's models and scoring what comes out with the music tests. Kept
apart from lms.py, whose text keys the cached runs."""

import music
import music_checks as checks
import numpy as np
import torch
from lab import codec as codec_lib
from lms import PAD, Q, undelay


def sample_events(model, seed, temperature=1.0, max_len=80, prompt=None, context=None):
    """One tune's events, from BOS (or a prompt) until EOS or max_len tokens. `context` caps
    how many tokens the model sees: lab.gpt's table of positions ends at its block size."""
    g = torch.Generator().manual_seed(seed)
    ids = list(prompt or [music.BOS])
    context = context or model.cfg.block_size
    with torch.no_grad():
        while len(ids) < max_len and ids[-1] != music.EOS:
            logits = model(torch.tensor([ids[-context:]]))[0, -1] / temperature
            ids.append(int(torch.multinomial(logits.softmax(-1), 1, generator=g)))
    return ids


def sample_audio(model, seed, temperature=1.0):
    """Codes (T, Q) of one generated clip: the delay pattern filled step by step, each step's Q
    tokens drawn at once, PAD where the pattern has no token."""
    g = torch.Generator().manual_seed(seed)
    S = model.position.num_embeddings
    steps = torch.full((1, 1, Q), PAD, dtype=torch.long)
    with torch.no_grad():
        for s in range(1, S):
            logits = model(steps)[0, -1] / temperature
            new = torch.multinomial(logits.softmax(-1), 1, generator=g)[:, 0]
            for q in range(Q):
                if not 0 <= s - q - 1 < S - Q:
                    new[q] = PAD
            steps = torch.cat([steps, new[None, None]], 1)
    return undelay(steps[0])


def rates(results):
    """Pass rates in % of (key, beat, cadence, all three) over a list of test triples."""
    r = np.array(results, dtype=float)
    return (100 * r.mean(0)).tolist() + [100 * r.all(1).mean()] if len(r) else [0, 0, 0, 0]


def score_events(samples):
    """(share well formed, rates) of event samples; a malformed sample fails every test."""
    notes = [music.notes_of(s) for s in samples]
    triples = [checks.tests(n) if n else (False, False, False) for n in notes]
    return 100 * np.mean([n is not None for n in notes]), rates(triples)


def score_audio(codes_list, codec_model):
    """(mean share of onsets on the grid, rates) of generated codes, decoded, transcribed."""
    grid, triples = [], []
    for codes in codes_list:
        wave = codec_lib.rvq_decode(codec_model, codes)
        notes, on_grid = checks.transcribe(wave)
        grid.append(on_grid)
        key, beat, cadence = checks.tests(notes)
        triples.append((key, beat and on_grid >= 0.9, cadence))
    return 100 * float(np.mean(grid)), rates(triples)
