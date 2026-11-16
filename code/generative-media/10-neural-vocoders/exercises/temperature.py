"""Exercise 6: the WaveNet of s04 on the first 0.5 s of the chapter's utterance, sampled from its
softmax, from a sharpened softmax (temperature 0.7), and by always taking the likeliest class."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lab import audio, speech, vocoder  # noqa: E402
from s03_mulaw import mulaw_decode  # noqa: E402
from s04_tiny_wavenet import load  # noqa: E402
from s05_ar_cost import generate  # noqa: E402

model, _ = load()
wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)[:8000]
mel = vocoder.features(wave.astype(np.float64))
last = model.out[-1]
for name, scale in (("sampled, temperature 1", 1.0), ("temperature 0.7", 1 / 0.7),
                    ("likeliest class", 1e4)):
    with torch.no_grad():
        weight, bias = last.weight.clone(), last.bias.clone()
        last.weight.mul_(scale)
        last.bias.mul_(scale)  # logits times scale: softmax at temperature 1 / scale
        y = mulaw_decode(generate(model, mel, len(x))[0])
        last.weight.copy_(weight)
        last.bias.copy_(bias)
    sc = audio.spectral_convergence(np.abs(audio.stft(x)), np.abs(audio.stft(y)))
    print(f"{name:<22}: RMS {audio.rms_dbfs(y):6.1f} dBFS (original {audio.rms_dbfs(x):.1f}),"
          f" spectral convergence {sc:.3f}")
