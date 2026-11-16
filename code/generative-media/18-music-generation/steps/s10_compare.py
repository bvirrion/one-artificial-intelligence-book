"""Symbols against sound: the music tests on what each model writes, with its size and how
many tokens it spends on a second of music. The rendered grammar, transcribed, is the
reference for the audio models."""

import gen
import lms
import music
import music_checks as checks
from lab import codec

if __name__ == "__main__":
    codec_model = codec.codec("init", lms.DATA)[0]
    real = [codec.rvq_encode(codec_model, music.render(music.tune(90_000 + i)[1]))
            for i in range(40)]
    rows = [("grammar, through the codec", "-", 160, gen.score_audio(real, codec_model)[1])]
    model, run = lms.lm("events")
    made = gen.score_events([gen.sample_events(model, 1000 + i) for i in range(200)])[1]
    rows.append(("events model", f"{run['params']:,}", 12.9, made))
    for name in ("audio", "audio_big"):
        model, run = lms.lm(name)
        clips = [gen.sample_audio(model, 3000 + i) for i in range(40)]
        r = gen.score_audio(clips, codec_model)[1]
        rows.append((f"{name} model", f"{run['params']:,}", 160, r))
    print("model                       parameters  tokens/s   key    beat  cadence  all three")
    for label, params, rate, r in rows:
        print(f"{label:<26} {params:>11}  {rate:8}  {r[0]:5.1f}% {r[1]:5.1f}%  {r[2]:5.1f}%"
              f"  {r[3]:6.1f}%")
    notes = gen.rates([checks.tests(music.tune(90_000 + i)[1]) for i in range(40)])
    print(f"the same 40 tunes as notes: {notes[3]:.1f}% pass all three")
