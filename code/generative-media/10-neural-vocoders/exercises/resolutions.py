"""Exercise 5: the multi-resolution STFT loss of three generators, split by resolution and into
its two terms (magnitudes floored at lab.vocoder.LOG_FLOOR, as in training), on the 4 validation
utterances of lab.vocoder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from lab import vocoder  # noqa: E402
from s06_upsampler import load  # noqa: E402
from s09_discriminator import load_gan  # noqa: E402

models = {"L1": load()[0], "STFT": vocoder.vocoder("stft")[0], "GAN": load_gan()}
print("model   window   spectral convergence   log-magnitude error")
for name, model in models.items():
    for n_fft, hop, win in vocoder.RESOLUTIONS:
        sc, mag = [], []
        for u in vocoder.VALIDATION:
            real = torch.tensor(u.wave, dtype=torch.float32)
            fake = torch.tensor(vocoder.synthesize(model, u.wave), dtype=torch.float32)
            window = torch.hann_window(win)
            r, f = (torch.stft(v, n_fft, hop, win, window, return_complex=True).abs()
                    .clamp(min=vocoder.LOG_FLOOR)
                    for v in (real, fake))
            sc.append(float(torch.linalg.norm(r - f) / torch.linalg.norm(r)))
            mag.append(float((r.log() - f.log()).abs().mean()))
        print(f"{name:<6}  {win:6d}   {sum(sc) / len(sc):20.3f}   {sum(mag) / len(mag):19.3f}")
