"""The melody grammar: a major key, a one-bar motif, the motif a step higher or lower, a new
motif, a cadence onto the tonic. One tune as notes, and what 2,000 tunes look like."""

import music
import numpy as np

NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


def name(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


if __name__ == "__main__":
    tonic, notes = music.tune(0)
    print(f"tune 0, {NAMES[tonic % 12]} major, {len(notes)} notes:")
    for bar in range(music.BARS):
        inside = [n for n in notes if n[1] // music.BAR == bar]
        print(f"  bar {bar + 1}: " + " ".join(f"{name(p)}/{d}" for p, _, d in inside))
    tunes = [music.tune(i)[1] for i in range(2000)]
    lengths = [len(t) for t in tunes]
    pitches = [p for t in tunes for p, _, _ in t]
    distinct = len({tuple(t) for t in tunes})
    print(f"2,000 tunes: {np.mean(lengths):.1f} notes on average ({min(lengths)} to"
          f" {max(lengths)}), pitches {name(min(pitches))} to {name(max(pitches))},"
          f" {distinct:,} distinct")
