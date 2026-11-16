"""Our STFT against torch.stft: the same numbers only when every convention matches."""
import warnings

import numpy as np
import torch
from lab import audio, speech

wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
ours = audio.stft(wave)
x = torch.tensor(wave, dtype=torch.float64)
n_fft, win, hop = audio.N_FFT, audio.WIN, audio.HOP
hann = torch.hann_window(win, periodic=True, dtype=torch.float64)


def compare(name, spec):
    spec = spec.numpy()
    if spec.shape != ours.shape:
        print(f"{name:>34}: shape {spec.shape}, ours {ours.shape}")
        return
    error = np.abs(np.abs(spec) - np.abs(ours)).max() / np.abs(ours).max()
    print(f"{name:>34}: largest magnitude difference {error:.1e} of the peak")


options = dict(hop_length=hop, win_length=win, return_complex=True)
compare("same conventions", torch.stft(x, n_fft, window=hann, pad_mode="reflect", **options))
with warnings.catch_warnings():  # torch warns that no window means a rectangular one
    warnings.simplefilter("ignore")
    compare("no window given (rectangular)",
            torch.stft(x, n_fft, pad_mode="reflect", **options))
compare("window, normalized=True", torch.stft(x, n_fft, window=hann, pad_mode="reflect",
                                               normalized=True, **options))
compare("window, pad_mode constant", torch.stft(x, n_fft, window=hann, **options))
uncentred = torch.stft(x, n_fft, window=hann, center=False, **options).numpy()
compare("window, center=False", torch.from_numpy(uncentred))
print(f"center=False frame 0 starts at sample 0, ours at -{n_fft // 2}:"
      f" {n_fft // 2 / hop:.1f} hops later")
for shift in (0, 2):
    a, b = np.abs(uncentred), np.abs(ours[:, shift:shift + uncentred.shape[1]])
    print(f"  against our frame k + {shift}: largest difference"
          f" {np.abs(a - b).max() / b.max():.2f} of the peak")
