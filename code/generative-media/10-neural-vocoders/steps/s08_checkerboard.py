"""Kernels that are not a multiple of the stride: 12, 7 and 6 for strides 8, 5 and 4."""
import numpy as np
import torch
from lab import audio, vocoder
from lab.stepruns import trained

KERNELS = (12, 7, 6)


def train(name, steps, kernels):
    return vocoder.train_vocoder({"loss": "stft", "steps": steps, "kernels": kernels})


# The training runs: about 6 minutes, once, then from the cache.
def load():
    run = trained(__file__, "checkerboard", 3000, list(KERNELS))
    model = vocoder.Generator(kernels=KERNELS)
    model.load_state_dict(run["state"])
    return model.eval()


def lines(model, seconds=1.0):
    """The output for silence, every band at the floor: its level and strongest lines."""
    frames = int(seconds * audio.SR / vocoder.HOP)
    with torch.no_grad():
        silence = torch.full((1, vocoder.N_MELS, frames), np.log(audio.FLOOR))
        y = model(silence)[0, 0].double().numpy()
    spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    freqs = np.fft.rfftfreq(len(y), 1 / audio.SR)
    peaks = [k for k in range(1, len(spectrum) - 1)
             if spectrum[k] >= spectrum[k - 1] and spectrum[k] >= spectrum[k + 1]]
    peaks = sorted(peaks, key=lambda k: -spectrum[k])[:4]
    return audio.rms_dbfs(y), sorted(round(freqs[k]) for k in peaks)


models = {"kernels 2 x stride": vocoder.vocoder("stft")[0], "kernels 12, 7, 6": load()}
for name, model in models.items():
    level, freqs = lines(model)
    s = vocoder.scores(lambda x, m=model: vocoder.synthesize(m, x))
    print(f"{name}: spectral convergence {s['sc']:.3f}; from silence {level:.1f} dBFS,"
          f" strongest lines at {', '.join(map(str, freqs))} Hz")
