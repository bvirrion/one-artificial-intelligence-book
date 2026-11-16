"""Acceptance: every measure of the bar, on new sentences of the six voices and of S7."""
import time

import numpy as np
import torch
from lab import audio, speech, vocoder
from s01_spec import BAR, passes
from s02_data import accept_set
from s04_run import load


def measure(model, utterances, rule):
    """Spectral convergence, log-mel error, vowel frames right, real-time factor (best of 3
    runs)."""
    sc, mel, right, frames, seconds = [], [], 0, 0, 0.0
    for u in utterances:
        x = u.wave.astype(np.float64)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            y = vocoder.synthesize(model, x)
            times.append(time.perf_counter() - start)
        seconds += min(times)
        sc.append(audio.spectral_convergence(np.abs(audio.stft(x)), np.abs(audio.stft(y))))
        mel.append(np.abs(audio.log_mel(x) - audio.log_mel(y)).mean())
        r, n = rule.right(y, u.alignment)
        right, frames = right + r, frames + n
    total = sum(len(u.wave) for u in utterances) / audio.SR
    return np.mean(sc), np.mean(mel), 100 * right / frames, seconds / total


def silence_level(model, seconds=1.0):
    with torch.no_grad():
        frames = torch.full((1, vocoder.N_MELS, int(100 * seconds)), np.log(audio.FLOOR))
        return audio.rms_dbfs(model(frames)[0, 0].double().numpy())


if __name__ == "__main__":
    model, _ = load()
    rule = vocoder.VowelRule()
    inside, s7 = accept_set()
    sc, mel, vowels, rtf = measure(model, inside, rule)
    right, frames = np.sum([rule.right(u.wave, u.alignment) for u in inside], axis=0)
    _, mel7, vowels7, _ = measure(model, s7, rule)
    print(f"six voices: vowels right {vowels:.1f}% against {100 * right / frames:.1f}% for the"
          f" originals, of {frames:,} vowel frames")
    print(f"S7: log-mel error {mel7:.2f}, vowels right {vowels7:.1f}%")
    values = {"spectral convergence": sc, "log-mel error (nats)": mel,
              "vowel accuracy, points under the originals": 100 * right / frames - vowels,
              "real-time factor, one thread": rtf,
              "held-out voice: log-mel error / in-voice": mel7 / mel,
              "output for silence (dBFS)": silence_level(model)}
    for name, value in values.items():
        verdict = "pass" if passes(name, value) else "FAIL"
        print(f"{name:<44} {value:8.3f}   bar {BAR[name][0]:6.2f}   {verdict}")
    old = vocoder.scores(lambda x: vocoder.synthesize(model, x), speech.corpus(12, seed=2))
    print(f"chapter 10's 12 utterances (training words, five voices): spectral convergence"
          f" {old['sc']:.3f}, log-mel error {old['mel']:.2f}")
    info = audio.write_wav(audio.sound_path("11-project-a-small-vocoder", "s7.wav"),
                           vocoder.synthesize(model, s7[0].wave.astype(np.float64)))
    print(f"wrote s7.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
