"""The same generator with the multi-resolution STFT loss instead of L1 on the waveform, its log
floored at lab.vocoder's 1e-3 and at 1e-7."""
import numpy as np
from lab import audio, speech, vocoder
from lab.stepruns import trained


def train(name, steps, floor):
    return vocoder.train_vocoder({"loss": "stft", "steps": steps, "floor": floor})


# The training runs: about 6 minutes, once, then from the cache.
from s06_upsampler import load  # noqa: E402  (the cached run reads only the lines above)

low = vocoder.Generator()
low.load_state_dict(trained(__file__, "low_floor", 3000, 1e-7)["state"])
stft, run = vocoder.vocoder("stft")  # lab.vocoder's run: the STFT loss, 3,000 steps
for step, loss, _, sc in run["log"][4::5]:
    print(f"step {step:4d}: STFT loss {loss:.3f}, spectral convergence {sc:.3f}")
models = {"L1 on the waveform": load()[0], "STFT loss, floor 1e-7": low.eval(),
          "STFT loss, floor 1e-3": stft}
for name, model in models.items():
    s = vocoder.scores(lambda x, m=model: vocoder.synthesize(m, x))
    print(f"{name:>21}: spectral convergence {s['sc']:.3f}, log-mel error {s['mel']:.2f},"
          f" above 4 kHz {s['high_db']:+.1f} dB")
wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
y = vocoder.synthesize(stft, wave.astype(np.float64))
info = audio.write_wav(audio.sound_path("10-neural-vocoders", "stft.wav"), y)
print(f"wrote stft.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
