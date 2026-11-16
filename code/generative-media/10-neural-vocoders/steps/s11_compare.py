"""Four vocoders from the same log-mel frames, on 12 new utterances: closeness to the original,
what the vowel rule of chapter 8 reads in their output, and time on one laptop thread (for each
utterance the fastest of 3 runs, one run for WaveNet)."""
import time

import numpy as np
import torch
from lab import audio, speech, vocoder
from s03_mulaw import mulaw_decode
from s04_tiny_wavenet import load as load_wavenet
from s05_ar_cost import generate
from s09_discriminator import load_gan

torch.manual_seed(0)
wavenet, stft, gan = load_wavenet()[0], vocoder.vocoder("stft")[0], load_gan()
pinv = np.linalg.pinv(audio.mel_filterbank())
vocoders = {
    "Griffin-Lim, 100": lambda x: audio.griffin_lim(
        np.maximum(pinv @ np.exp(audio.log_mel(x)), 0), 100, length=len(x)),
    "WaveNet": lambda x: mulaw_decode(generate(wavenet, vocoder.features(x), len(x))[0]),
    "STFT-loss generator": lambda x: vocoder.synthesize(stft, x),
    "GAN vocoder": lambda x: vocoder.synthesize(gan, x),
}
rule, tests = vocoder.VowelRule(), speech.corpus(12, seed=2)
total = sum(len(u.wave) for u in tests) / audio.SR
print(f"{len(tests)} utterances, {total:.1f} s")
print("vocoder               spectral conv.   log-mel error   vowels right   real-time factor")
for name, rebuild in vocoders.items():
    rebuild(tests[0].wave[:1600].astype(np.float64))  # once untimed: first calls pay set-up
    sc, mel, right, frames, seconds = [], [], 0, 0, 0.0
    for u in tests:
        x = u.wave.astype(np.float64)
        times = []
        for _ in range(1 if name == "WaveNet" else 3):  # the fastest of 3, except the slowest
            start = time.perf_counter()
            y = np.asarray(rebuild(x))[:len(x)]
            times.append(time.perf_counter() - start)
        seconds += min(times)
        sc.append(audio.spectral_convergence(np.abs(audio.stft(x)), np.abs(audio.stft(y))))
        mel.append(np.abs(audio.log_mel(x) - audio.log_mel(y)).mean())
        r, n = rule.right(y, u.alignment)
        right, frames = right + r, frames + n
    print(f"{name:<20}  {np.mean(sc):14.3f}  {np.mean(mel):14.2f}"
          f"  {100 * right / frames:12.1f}%  {seconds / total:17.4f}")
right, frames = np.sum([rule.right(u.wave, u.alignment) for u in tests], axis=0)
print(f"the originals: vowels right {100 * right / frames:.1f}% of {frames} frames")
