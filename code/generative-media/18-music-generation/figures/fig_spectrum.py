"""Chart data: the spectrum of the first eighth of held-out tune 90,001 (a G4, 392 Hz), as
rendered and as the "init" codec rebuilds it from four codebooks, 300 to 1,300 Hz in 1-Hz bins
read every 4 Hz, in dB below the loudest bin (s07)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import music  # noqa: E402
from lab import codec  # noqa: E402
from lms import DATA  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model = codec.codec("init", DATA)[0]
wave = music.render(music.tune(90_001)[1])
out = codec.rvq_decode(model, codec.rvq_encode(model, wave))[: len(wave)]
slot = int(music.EIGHTH * music.SR)
freqs = np.fft.rfftfreq(music.SR, 1 / music.SR)
spectra = [np.abs(np.fft.rfft(x[:slot] * np.hanning(slot), music.SR)) for x in (wave, out)]
with open(OUT / "spectrum.csv", "w", encoding="utf8") as f:
    f.write("hz,original,codec\n")
    for i in range(300, 1301, 4):
        db = [20 * np.log10(s[i] / s.max() + 1e-6) for s in spectra]
        f.write(f"{freqs[i]:.0f},{db[0]:.1f},{db[1]:.1f}\n")
