"""lab.speech's six synthetic speakers: what makes each voice, and its pitch as measured. Every
voice of this chapter is made by these formulas; none is a recording of anyone."""

import numpy as np
from lab import speech, tts

if __name__ == "__main__":
    print("speaker   f0 Hz   formants   tilt   jitter   rate   breath   measured f0")
    for s in speech.SPEAKERS:
        u = speech.utterance(7, s, (4, 4))
        f0 = tts.pitch_track(u.wave)
        measured = np.median(f0[f0 > 0])
        print(
            f"{s.name:<7} {s.f0:7.0f}   {s.formant_scale:8.2f}   {s.tilt:4.2f}"
            f"   {s.jitter:6.3f}   {s.rate:4.2f}   {s.breath:6.3f}   {measured:8.0f}"
        )
    print(f"the same sentence by each: '{u.text}'")
    new = [speech.make_speaker(i) for i in range(1000)]
    f0s, scales = [v.f0 for v in new], [v.formant_scale for v in new]
    print(
        f"make_speaker: 1,000 new voices, f0 {min(f0s):.0f} to {max(f0s):.0f} Hz,"
        f" formant scale {min(scales):.2f} to {max(scales):.2f}"
    )
