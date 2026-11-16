"""The same phase in every frame: each frame is a pulse at its centre, a click every hop."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, _ = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
centre = (-1.0) ** np.arange(magnitude.shape[0])  # phase 0 measured from each frame's centre
y = audio.istft(magnitude * centre[:, None], length=len(x))
spectrum = np.abs(np.fft.rfft(y))
freqs = np.fft.rfftfreq(len(y), 1 / audio.SR)
low = (freqs > 50) & (freqs < 150)
print(f"zero phase: SNR {audio.snr_db(x, y):.2f} dB; strongest component in 50 to 150 Hz "
      f"at {freqs[low][np.argmax(spectrum[low])]:.1f} Hz")
print(f"frame rate: {audio.SR / audio.HOP:.0f} Hz; speaker's mean pitch: "
      f"{speech.BY_NAME['S1'].f0:.0f} Hz")
info = audio.write_wav(audio.sound_path("09-phase", "zero_phase.wav"), y)
print(f"wrote zero_phase.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
