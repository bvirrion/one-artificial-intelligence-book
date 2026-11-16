"""Exercise 6: s06's formant reading for the five vowels of speakers S1 (115 Hz) and S4 (230 Hz)."""
import numpy as np
from lab import audio, speech
from scipy.signal import find_peaks

freqs = np.arange(audio.N_FFT // 2 + 1) * audio.SR / audio.N_FFT
for name in ("S1", "S4"):
    speaker = speech.BY_NAME[name]
    wave, alignment = speech.synthesize(speech.read("sa mele lio pu"), speaker, seed=0)
    emphasised = np.append(wave[0], wave[1:] - 0.97 * wave[:-1])
    power = np.abs(audio.stft(emphasised)) ** 2
    errors = []
    for p, start, end in alignment:
        if p not in speech.VOWELS:
            continue
        a, b = round(start * 100), round(end * 100)
        mean = power[:, a + (b - a) // 3:b - (b - a) // 3 + 1].mean(axis=1)
        smooth = 10 * np.log10(np.convolve(mean, np.ones(5) / 5, mode="same"))
        peaks, _ = find_peaks(smooth[freqs < 3500 * speaker.formant_scale], prominence=2)
        true = np.array(speech._P[p][3]) * speaker.formant_scale
        found = freqs[peaks[:3]]
        error = np.abs(found - true).max() if len(found) == 3 else float("nan")
        errors.append(error)
        print(f"{name} /{p}/: true {' '.join(f'{v:4.0f}' for v in true)}, "
              f"read {' '.join(f'{v:4.0f}' for v in found)}, largest error {error:4.0f} Hz")
    print(f"{name}: f0 {speaker.f0:.0f} Hz, median of the largest errors {np.nanmedian(errors):.0f} Hz,"
          f" {int(np.isnan(errors).sum())} vowels with fewer than three peaks")
