"""Three music tests (key, beat, cadence) on notes, and a transcriber from sound back to notes
on the eighth-note grid, so that the same tests apply to generated audio."""

import numpy as np
from music import BAR, BARS, EIGHTH, HIGH, LOW, MAJOR, SR


def keys(notes):
    """The tonics (0-11) of the major keys whose scale holds every note."""
    classes = {p % 12 for p, _, _ in notes}
    return [k for k in range(12) if classes <= {(k + s) % 12 for s in MAJOR}]


def tests(notes):
    """(key, beat, cadence): every note in one major key; four whole bars with no note across
    a bar line; the last note is that key's tonic and lasts at least half a bar."""
    if not notes:
        return False, False, False
    fit = keys(notes)
    end = max(s + d for _, s, d in notes)
    beat = end == BAR * BARS and all(s // BAR == (s + d - 1) // BAR for _, s, d in notes)
    p, _, d = notes[-1]
    return bool(fit), beat, d >= BAR // 2 and p % 12 in fit


def transcribe(wave, sr=SR):
    """Notes from sound on the eighth-note grid: in each eighth, the pitch whose six harmonics
    hold the most energy; a note starts where the pitch changes or the level rises. Also
    returns the share of onsets, found at 5-ms resolution, within 20 ms of the grid."""
    slot, n = int(EIGHTH * sr), len(wave) // int(EIGHTH * sr)
    freqs = np.fft.rfftfreq(slot, 1 / sr)
    cand = np.arange(LOW, HIGH + 1)
    rows = []
    for j in range(n):
        x = wave[j * slot : (j + 1) * slot]
        mag = np.abs(np.fft.rfft(x * np.hanning(slot)))
        f0 = 440 * 2 ** ((cand - 69) / 12)
        score = [sum(np.interp(k * f, freqs, mag) for k in range(1, 4)) for f in f0]
        rows.append((int(cand[int(np.argmax(score))]), float(np.sqrt(np.mean(x**2)))))
    env = np.sqrt(np.convolve(wave**2, np.ones(80) / 80, "same"))[::80]
    rise = np.flatnonzero((env[1:] > 1.5 * env[:-1] + 1e-3) & (env[1:] > 0.05 * env.max()))
    rise = rise[np.concatenate([[True], np.diff(rise) > 4])] * 0.005 if len(rise) else rise
    starts = {int(round(t / EIGHTH)) for t in rise}
    off = np.abs((rise + EIGHTH / 2) % EIGHTH - EIGHTH / 2)
    on_grid = np.mean(off < 0.02) if len(rise) else 0
    loud = max([r for _, r in rows] + [1e-9])
    notes = []
    for j, (p, r) in enumerate(rows):
        if r < 0.05 * loud:
            continue
        held = notes and notes[-1][1] + notes[-1][2] == j and p == notes[-1][0]
        if held and j not in starts:
            notes[-1] = (p, notes[-1][1], notes[-1][2] + 1)
        else:
            notes.append((p, j, 1))
    return notes, float(on_grid)



def partials(wave, notes, sr=SR):
    """(f0, found) per note: its fundamental, and the frequency of the strongest partial within
    15% of it in the note's first eighth, read with 1-Hz bins."""
    slot = int(EIGHTH * sr)
    freqs = np.fft.rfftfreq(sr, 1 / sr)
    out = []
    for p, s, _ in notes:
        mag = np.abs(np.fft.rfft(wave[s * slot : (s + 1) * slot] * np.hanning(slot), sr))
        f0 = 440 * 2 ** ((p - 69) / 12)
        band = (freqs > 0.85 * f0) & (freqs < 1.15 * f0)
        out.append((f0, float(freqs[band][np.argmax(mag[band])])))
    return out
