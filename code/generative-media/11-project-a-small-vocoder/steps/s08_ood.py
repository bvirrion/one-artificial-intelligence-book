"""Inputs it never heard: a whisper (noise through the formants, no pitch) and a tone sweeping
from 100 Hz to 4 kHz. What the vocoder makes of them, and how periodic the result is."""
from dataclasses import replace

import numpy as np
from lab import audio, speech, vocoder
from s04_run import load


def periodicity(x, sr=audio.SR):
    """Median over 40 ms frames of the autocorrelation peak at lags of 2.5 to 12.5 ms, each lag
    divided by its overlap: near 1 for a steady tone, near 0 for noise."""
    peaks, lags = [], np.arange(40, 200)
    for start in range(0, len(x) - 640, 160):
        f = x[start:start + 640] - x[start:start + 640].mean()
        a = np.correlate(f, f, "full")[639:]
        if a[0] > 1e-4:
            peaks.append((a[lags] / (640 - lags) / (a[0] / 640)).max())
    return float(np.median(peaks))


WHISPERER = replace(speech.SPEAKERS[0], name="W", f0=1e-3, jitter=0.0, breath=1.0)  # no pitch


def inputs():
    words = speech.read("sa mele lio pu")
    t = np.arange(2 * audio.SR) / audio.SR
    sweep = 0.1 * np.sqrt(2) * np.sin(2 * np.pi * 100 * (40 ** (t / 2) - 1) * 2 / np.log(40))
    return {"voiced (S1)": speech.synthesize(words, speech.SPEAKERS[0], seed=0)[0],
            "whisper (S1)": speech.synthesize(words, WHISPERER, seed=0)[0],
            "sweep 0.1-4 kHz": sweep}


if __name__ == "__main__":
    model, _ = load()
    print("input             periodicity in -> out  spectral conv.  log-mel error  level")
    for name, x in inputs().items():
        x = np.asarray(x, dtype=np.float64)
        y = vocoder.synthesize(model, x)
        sc = audio.spectral_convergence(np.abs(audio.stft(x)), np.abs(audio.stft(y)))
        err = np.abs(audio.log_mel(x) - audio.log_mel(y)).mean()
        print(f"{name:<16}  {periodicity(x):10.2f} -> {periodicity(y):4.2f}   {sc:14.3f}"
              f"   {err:13.2f}   {audio.rms_dbfs(y):5.1f} dBFS")
        wav = f"ood_{name.split()[0]}.wav"
        info = audio.write_wav(audio.sound_path("11-project-a-small-vocoder", wav), y)
        print(f"  wrote {wav}: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
