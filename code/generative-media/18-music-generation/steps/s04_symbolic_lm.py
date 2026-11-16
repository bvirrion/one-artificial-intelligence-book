"""lab.gpt on note events: 4 blocks of width 64, 128 tokens of context, trained on 4,000 tunes
(cached run). The loss, and three tunes it writes."""

import gen
import lms
import music
from s01_grammar import name

if __name__ == "__main__":
    model, run = lms.lm("events")
    minutes = run["seconds"] / 60
    print(f"{run['params']:,} parameters, trained in {minutes:.1f} min on one thread")
    print("loss " + ", ".join(f"{loss:.2f} at {step}" for step, loss in run["log"][9::10]))
    for seed in range(3):
        notes = music.notes_of(gen.sample_events(model, seed))
        if notes is None:
            print(f"sample {seed}: not well formed")
            continue
        bars = [" ".join(f"{name(p)}/{d}" for p, s, d in notes if s // music.BAR == b)
                for b in range(music.BARS)]
        print(f"sample {seed}: " + " | ".join(bars))
