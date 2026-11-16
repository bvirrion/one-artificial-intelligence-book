"""Melody conditioning: give the model a first bar and let it continue. The grammar repeats
its first bar a step higher or lower: does the continuation do the same, with the prompt's
rhythm and the direction of each of its steps? Prompts from 100 held-out tunes, and 100
motifs whose rhythm the grammar never uses."""

import gen
import lms
import music
import music_checks as checks
import numpy as np


def shape(notes, bar):
    """The rhythm and the up or down of each step, of the notes in one bar."""
    inside = [n for n in notes if n[1] // music.BAR == bar]
    return [d for _, _, d in inside], np.sign(np.diff([p for p, _, _ in inside])).tolist()


def foreign(seed):
    """A first bar in rhythm 3-3-2, which no tune of the grammar has, in a random major key."""
    rng = np.random.default_rng([11, seed])
    tonic, start = int(rng.integers(55, 67)), int(rng.integers(0, 5))
    degrees = start + np.cumsum([0, *rng.choice((-1, 1, 2), 2)])
    starts, lengths = (0, 3, 6), (3, 3, 2)
    return [(music.pitch(tonic, int(g)), s, d)
            for g, s, d in zip(degrees, starts, lengths, strict=True)]


def first_bar(seed):
    return [n for n in music.tune(seed)[1] if n[1] < music.BAR]


if __name__ == "__main__":
    model = lms.lm("events")[0]
    prompts = (("held-out first bars", [first_bar(90_000 + i) for i in range(100)]),
               ("rhythm 3-3-2", [foreign(i) for i in range(100)]))
    for label, firsts in prompts:
        kept, passed = 0, []
        for i, first in enumerate(firsts):
            prompt = music.events(first)[:-1]
            notes = music.notes_of(gen.sample_events(model, 4000 + i, prompt=prompt))
            if notes:
                kept += shape(notes, 1) == shape(first, 0)
            passed.append(checks.tests(notes) if notes else (False,) * 3)
        r = gen.rates(passed)
        print(f"{label:<20} bar 2 repeats bar 1's shape: {kept:3d}/100;"
              f" all three tests {r[3]:5.1f}%")
