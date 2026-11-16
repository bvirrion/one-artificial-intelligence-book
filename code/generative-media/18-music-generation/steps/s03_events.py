"""Note events as tokens: note-on and note-off for each of 37 pitches, time shifts of 1 to 8
eighths, a start and an end. The first bar of tune 0 as tokens, the round trip on 2,000
tunes, and tokens per bar and per second."""

import music
import numpy as np
from s01_grammar import name


def word(t):
    if t == music.BOS:
        return "START"
    if t == music.EOS:
        return "END"
    if t >= music.SHIFT:
        return f"SHIFT {t - music.SHIFT + 1}"
    if t >= music.OFF:
        return f"OFF {name(t - music.OFF + music.LOW)}"
    return f"ON {name(t + music.LOW)}"


if __name__ == "__main__":
    tokens = music.events(music.tune(0)[1])
    print(f"vocabulary {music.VOCAB} tokens; tune 0 is {len(tokens)} tokens, the first bar:")
    print("  " + ", ".join(word(t) for t in tokens[:16]))
    tunes = [music.tune(i)[1] for i in range(2000)]
    same = sum(music.notes_of(music.events(t)) == t for t in tunes)
    n = np.mean([len(music.events(t)) for t in tunes])
    seconds = music.BARS * music.BAR * music.EIGHTH
    print(f"round trip exact on {same:,} of 2,000 tunes")
    print(f"{n:.1f} tokens a tune: {n / music.BARS:.1f} a bar, {n / seconds:.1f} a second")
