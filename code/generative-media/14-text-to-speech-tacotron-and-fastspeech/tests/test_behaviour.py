"""What the chapter's code does, on untrained models and generated speech (no cached run): the
spelling rules, the tokens and durations, the guided-attention penalty, the length regulator,
the padding mask, the shapes, and the counting of skipped and repeated sounds."""

import sys
from pathlib import Path

import numpy as np
import torch
from lab import audio, speech, tts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s05_free_running import faults, seeds, sentences  # noqa: E402


def test_rules_read_every_word():
    assert all(tts.g2p(speech.spell(w)) == list(w) for w in speech.LEXICON)
    assert len(tts.TOKENS) == 21


def test_durations_sum_to_the_frames():
    for u in tts.corpus(5, seed=3):
        n = audio.log_mel(u.wave).shape[1]
        d = tts.durations(u, n)
        assert sum(d) == n and len(d) == len(tts.tokens(u.text)) and min(d) >= 0
        assert all(
            x == 0 for x, t in zip(d, tts.tokens(u.text), strict=True) if tts.TOKENS[t] == "|"
        )


def test_guide_is_zero_on_the_diagonal():
    w = tts.guide(10, torch.tensor([10]), torch.tensor([10]))[0]
    assert torch.allclose(torch.diagonal(w), torch.zeros(10), atol=1e-6)
    assert abs(float(w[0, 5]) - (1 - np.exp(-0.25 / 0.08))) < 1e-5


def test_length_regulator():
    h = torch.arange(1.0, 4.0)[None, :, None]
    assert tts.length_regulate(h, torch.tensor([[2, 0, 3]]))[0, :, 0].tolist() == [
        1,
        1,
        3,
        3,
        3,
    ]


def test_padding_does_not_change_the_frames():
    torch.manual_seed(0)
    model = tts.DurationTTS().eval()
    toks = torch.tensor([tts.tokens("kasi mi.")])
    dur = torch.tensor([[3] * toks.shape[1]])
    with torch.no_grad():
        h, _ = model.encode(toks, torch.tensor([toks.shape[1]]))
        alone = model.decode(h, dur)
        padded = model.decode(
            torch.cat([h, torch.zeros(1, 4, model.d)], 1),
            torch.cat([dur, torch.zeros(1, 4, dtype=torch.long)], 1),
        )
    assert torch.allclose(alone, padded[:, : alone.shape[1]], atol=1e-5)


def test_shapes_and_sizes():
    torch.manual_seed(0)
    b = tts.collate([tts.example(u) for u in tts.corpus(2, seed=1)])
    model = tts.AttentionTTS()
    frames, stop, weights = model(b["tokens"], b["n_tok"], b["mel"])
    assert frames.shape[2] == 40 and stop.shape[1] * tts.R == frames.shape[1]
    assert weights.shape[2] == b["tokens"].shape[1]
    assert sum(p.numel() for p in model.parameters()) == 327218
    assert sum(p.numel() for p in tts.DurationTTS().parameters()) == 508841


def test_faults_counts_skips_and_repeats():
    toks = tts.tokens("ka mi.")  # <s> k a | m i .
    eye = np.eye(len(toks))
    assert faults(eye, toks) == (0, 0)
    assert faults(eye[[0, 1, 2, 4, 5, 6]], toks) == (0, 0)  # the boundary may be passed over
    assert faults(eye[[0, 1, 4, 5, 6]], toks)[0] == 1  # "a" never a peak
    assert faults(eye[[0, 1, 2, 1, 2, 4, 5, 6]], toks)[1] == 2  # back to "k", then "a"


def test_sentences_match_their_speech():
    for n in (2, 6):
        u = speech.utterance(seeds(n)[0], tts.SPEAKER, (n, n))
        assert u.text == sentences(n)[0] and len(u.text.split()) == n
