"""The spectrogram in dB, and each vowel's formants read from it against the synthesiser's."""
import numpy as np
from lab import audio, speech
from scipy.signal import find_peaks

speaker = speech.BY_NAME["S1"]
wave, alignment = speech.synthesize(speech.read("sa mele lio pu"), speaker, seed=0)
emphasised = np.append(wave[0], wave[1:] - 0.97 * wave[:-1])  # lifts the highs, 6 dB an octave
power = np.abs(audio.stft(emphasised)) ** 2
db = 10 * np.log10(power + 1e-12)
print(f"spectrogram {db.shape}: loudest cell {db.max():.1f} dB, quietest {db.min():.1f} dB")
freqs = np.arange(power.shape[0]) * audio.SR / audio.N_FFT


def formants(start, end):
    """The three lowest peaks of the middle third's mean spectrum, smoothed over 5 bins."""
    a, b = round(start * 100), round(end * 100)  # frames are 10 ms apart
    mean = power[:, a + (b - a) // 3:b - (b - a) // 3 + 1].mean(axis=1)
    smooth = 10 * np.log10(np.convolve(mean, np.ones(5) / 5, mode="same"))
    peaks, _ = find_peaks(smooth[freqs < 3500], prominence=2)
    return freqs[peaks[:3]]


print("vowel   true F1 F2 F3 (Hz)    read from the spectrogram   largest error")
for p, start, end in alignment:
    if p in speech.VOWELS:
        true = np.array(speech._P[p][3]) * speaker.formant_scale
        found = formants(start, end)
        error = np.abs(found - true).max() if len(found) == 3 else float("nan")
        print(f"  {p}     {true[0]:4.0f} {true[1]:4.0f} {true[2]:4.0f}"
              f"        {' '.join(f'{f:4.0f}' for f in found):>16}         {error:5.0f} Hz")
