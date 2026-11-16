"""Chapter 18's music: a seeded grammar of four-bar melodies in a major key, note events as
tokens, and additive synthesis to sound. No recording and no copied score: every tune is
drawn from this grammar. The music tests and the transcriber are in checks.py."""

import numpy as np

SR = 16000
EIGHTH = 0.125  # seconds: 120 beats a minute, eight eighths a bar of 4/4
BAR, BARS = 8, 4
MAJOR = (0, 2, 4, 5, 7, 9, 11)
LOW, HIGH = 48, 84  # MIDI pitches the tokens can name
RHYTHMS = ((2, 2, 2, 2), (1, 1, 2, 2, 2), (2, 1, 1, 2, 2), (3, 1, 2, 2), (2, 2, 1, 1, 2),
           (1, 1, 1, 1, 2, 2), (4, 2, 2), (2, 2, 4))
CADENCES = (((2, 2), (2, 1), (4, 0)), ((2, 4), (2, 1), (4, 0)), ((1, 2), (1, 1), (2, 1), (4, 0)))


def pitch(tonic, degree):
    """MIDI pitch of a scale degree (0 is the tonic; 7 the octave above)."""
    return tonic + 12 * (degree // 7) + MAJOR[degree % 7]


def motif(rng, start):
    """One bar: a rhythm and a walk of scale degrees by steps of -2 to +2 from `start`."""
    rhythm = RHYTHMS[rng.integers(len(RHYTHMS))]
    steps = rng.choice((-2, -1, 1, 2), size=len(rhythm) - 1, p=(0.15, 0.35, 0.35, 0.15))
    return rhythm, np.concatenate([[start], start + np.cumsum(steps)]).clip(-3, 10)


def tune(seed):
    """(tonic, notes): notes are (pitch, start in eighths, length in eighths). Bars: a motif,
    the motif again a step higher or lower, a new motif, and a cadence onto the tonic."""
    rng = np.random.default_rng([18, seed])
    tonic = int(rng.integers(55, 67))
    rhythm, degrees = motif(rng, int(rng.choice((0, 2, 4))))
    shift = int(rng.choice((-1, 1, 2)))
    other = motif(rng, int(degrees[-1]))
    cadence = CADENCES[rng.integers(len(CADENCES))]
    bars = [(rhythm, degrees), (rhythm, (degrees + shift).clip(-3, 10)), other,
            ([d for d, _ in cadence], np.array([g for _, g in cadence]))]
    notes, t = [], 0
    for lengths, degs in bars:
        for d, g in zip(lengths, degs, strict=True):
            notes.append((pitch(tonic, int(g)), t, int(d)))
            t += int(d)
    return tonic, notes


# Tokens: note-on and note-off for each pitch, time shifts of 1 to 8 eighths, start and end.
N_PITCH = HIGH - LOW + 1
ON, OFF, SHIFT = 0, N_PITCH, 2 * N_PITCH
BOS, EOS = SHIFT + BAR, SHIFT + BAR + 1
VOCAB = EOS + 1


def events(notes):
    """Note events: note-on, a time shift for its length, note-off; silence as a bare shift."""
    out, t = [BOS], 0
    for p, start, length in notes:
        if start > t:
            out.append(SHIFT + start - t - 1)
        out += [ON + p - LOW, SHIFT + length - 1, OFF + p - LOW]
        t = start + length
    return out + [EOS]


def notes_of(tokens):
    """Back from events to notes; None if the sequence is not well formed (a note-off without
    its note-on, two notes at once, a note never ended, a shift beyond one bar)."""
    notes, t, sounding = [], 0, None
    for tok in tokens:
        if tok in (BOS, EOS):
            continue
        if tok >= SHIFT:
            t += tok - SHIFT + 1
        elif tok >= OFF:
            if sounding is None or sounding[0] != tok - OFF + LOW:
                return None
            notes.append((sounding[0], sounding[1], t - sounding[1]))
            sounding = None
        else:
            if sounding is not None:
                return None
            sounding = (tok + LOW, t)
    return None if sounding is not None or not notes else notes


def render(notes, sr=SR):
    """Additive synthesis: six harmonics at 1/k, a 10-ms attack and an exponential decay."""
    end = max(s + d for _, s, d in notes)
    wave = np.zeros(int((end * EIGHTH + 0.1) * sr))
    for p, start, length in notes:
        n = int(length * EIGHTH * sr)
        t = np.arange(n) / sr
        f0 = 440 * 2 ** ((p - 69) / 12)
        tone = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 7) if k * f0 < sr / 2)
        env = np.minimum(t / 0.01, 1) * np.exp(-3 * t) * np.minimum((n - np.arange(n)) / 80, 1)
        a = int(start * EIGHTH * sr)
        wave[a : a + n] += 0.15 * tone * env
    return wave.astype(np.float32)


def training_waves(n, seed=0):
    """n rendered tunes (tunes 0 to n - 1 shifted by seed), the codec's training sound."""
    return [render(tune(seed + i)[1]) for i in range(n)]
