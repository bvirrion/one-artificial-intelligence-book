"""Exercise: real clips with a quiet background noise added, as any microphone records: the
share the detector trained on the GAN vocoder flags as synthetic, by the noise's level."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from detect import clips, detector, scores  # noqa: E402

if __name__ == "__main__":
    model, _ = detector("gan")
    real = clips("gan", "test")["real"]
    rms = real.pow(2).mean(1, keepdim=True).sqrt()
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(real.shape, generator=g)
    for snr in (None, 60, 50, 40, 30):
        x = real if snr is None else real + noise * rms * 10 ** (-snr / 20)
        flagged = float((scores(model, x) > 0.5).float().mean())
        label = "no noise" if snr is None else f"noise {snr} dB under the speech"
        print(f"{label:<30} real clips flagged as synthetic {100 * flagged:5.1f}%")
