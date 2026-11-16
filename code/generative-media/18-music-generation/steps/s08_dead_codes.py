"""Codebook usage while the codec trains: codes in use out of 64 in each codebook over the
last 200 steps, with k-means initialisation and dead-code resets ("init") and with neither
("plain", codebooks drawn at random). Then the plain codec's reconstruction."""

import music
import numpy as np
from lab import audio, codec
from lms import DATA

if __name__ == "__main__":
    print("step    codes in use, init      codes in use, plain     loss init  loss plain")
    runs = [codec.codec(name, DATA) for name in ("init", "plain")]
    for (step, li, ui), (_, lp, up) in zip(runs[0][1]["log"], runs[1][1]["log"], strict=True):
        if step % 400 == 200:
            print(f"{step:4d}    {str(ui):<22}  {str(up):<22}  {li:9.2f}  {lp:10.2f}")
    for name, (model, _) in zip(("init", "plain"), runs, strict=True):
        errors = []
        for i in range(20):
            wave = music.render(music.tune(90_000 + i)[1])
            out = codec.rvq_decode(model, codec.rvq_encode(model, wave))[: len(wave)]
            a, b = (np.abs(audio.stft(x)) + 1e-4 for x in (wave, out))
            errors.append(np.sqrt(np.mean((20 * np.log10(a / b)) ** 2)))
        print(f"{name}: log-spectral error {np.mean(errors):.1f} dB with all four codebooks")
