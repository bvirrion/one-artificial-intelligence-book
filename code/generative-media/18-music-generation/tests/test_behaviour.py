"""What the chapter's code does, with no cached model: the grammar and its tests, events and
back, the transcriber on rendered tunes, the partials, the delay pattern, and an untrained
codec's shapes."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import music  # noqa: E402
import music_checks as checks  # noqa: E402
from lab import codec  # noqa: E402
from lms import PAD, Q, delay, rotate, undelay  # noqa: E402


def test_grammar_passes_its_tests_and_round_trips():
    for seed in range(50):
        notes = music.tune(seed)[1]
        assert checks.tests(notes) == (True, True, True)
        assert all(music.LOW <= p <= music.HIGH for p, _, _ in notes)
        assert music.notes_of(music.events(notes)) == notes


def test_malformed_events_are_refused():
    ids = music.events(music.tune(0)[1])
    assert music.notes_of(ids[:-2]) is None  # the last note never ends
    assert music.notes_of(ids[:1] + ids[2:]) is None  # a note-off with no note-on


def test_tests_catch_each_fault():
    notes = music.tune(1)[1]
    p, s, d = notes[-1]
    assert not checks.tests(notes[:-1] + [(p, s, 1)])[2]
    assert not checks.tests(notes[:-1] + [(p + 1, s, d)])[0]
    assert not checks.tests([(notes[0][0], 0, music.BAR + 1), *notes[1:]])[1]


def test_transcriber_reads_renders_and_partials_find_pitch():
    for seed in range(5):
        notes = music.tune(seed)[1]
        wave = music.render(notes)
        got, on_grid = checks.transcribe(wave)
        assert got == notes and on_grid == 1.0
        f0, f = np.array(checks.partials(wave, notes)).T
        assert np.abs(12 * np.log2(f / f0)).max() < 0.1


def test_delay_pattern_is_invertible():
    codes = torch.randint(0, PAD, (10, Q))
    steps = delay(codes)
    assert steps.shape == (10 + Q, Q)
    assert (steps[0] == PAD).all() and (steps[-1, :-1] == PAD).all()
    assert torch.equal(undelay(steps), codes)


def test_rotary_depends_on_distance_only():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    seq = lambda v, n: v.expand(1, 1, n, 8)  # noqa: E731
    a = (rotate(seq(q, 6))[..., 2, :] * rotate(seq(k, 6))[..., 0, :]).sum()
    b = (rotate(seq(q, 6))[..., 5, :] * rotate(seq(k, 6))[..., 3, :]).sum()
    assert torch.allclose(a, b, atol=1e-5)


def test_codec_shapes():
    torch.manual_seed(0)
    model = codec.Codec().eval()
    wave = np.zeros(4 * codec.HOP + 7, dtype=np.float32)
    codes = codec.rvq_encode(model, wave)
    assert codes.shape == (5, codec.CODEBOOKS) and codes.max() < codec.CODES
    assert codec.rvq_decode(model, codes, 2).shape == (5 * codec.HOP,)
