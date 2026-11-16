"""lab.codec: a convolutional encoder to 40 frames a second, four residual codebooks of 64
codes, a mirrored decoder (cached run). 20 held-out tunes rebuilt from the first 1, 2, 3 or 4
codebooks: how far each note's pitch moves, and whether the music tests still pass."""

import gen
import music
import music_checks as checks
import numpy as np
from lab import audio, codec
from lms import DATA

if __name__ == "__main__":
    model, run = codec.codec("init", DATA)
    params = sum(p.numel() for p in model.parameters())
    print(f"{params:,} parameters, trained in {run['seconds'] / 60:.1f} min on one thread")
    rate = music.SR // codec.HOP
    print(f"{rate} frames a second x {codec.CODEBOOKS} codebooks = {rate * codec.CODEBOOKS}"
          f" tokens a second, {np.log2(codec.CODES):.0f} bits each")
    tunes = [music.tune(90_000 + i)[1] for i in range(20)]
    print("codebooks   kbit/s   pitch error   on a multiple of 40 Hz   all three tests")
    for n_q in range(1, codec.CODEBOOKS + 1):
        found, codes = [], []
        for notes in tunes:
            wave = music.render(notes)
            codes.append(codec.rvq_encode(model, wave)[:, :n_q])
            out = codec.rvq_decode(model, codes[-1])[: len(wave)]
            found += checks.partials(out, notes)
        f0, f = np.array(found).T
        error = np.mean(np.abs(12 * np.log2(f / f0)))
        on_40 = 100 * np.mean(np.abs(f - 40 * np.round(f / 40)) <= 2)
        kbit = rate * n_q * np.log2(codec.CODES) / 1000
        tests = gen.score_audio(codes, model)[1][3]
        print(f"{n_q:9d}   {kbit:6.2f}   {error:6.2f} semi   {on_40:17.0f}%   {tests:13.0f}%")
        if n_q in (1, codec.CODEBOOKS):
            audio.write_wav(audio.sound_path("18-music-generation", f"codec_{n_q}.wav"), out)
    f0, f = np.array([x for t in tunes for x in checks.partials(music.render(t), t)]).T
    on_40 = 100 * np.mean(np.abs(f - 40 * np.round(f / 40)) <= 2)
    print(f"the original tunes: pitch error {np.mean(np.abs(12 * np.log2(f / f0))):.2f} semi,"
          f" {on_40:.0f}% on a multiple of 40 Hz")
