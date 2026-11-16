"""Chart data: validation spectral convergence against training steps for the L1 generator, the
STFT-loss generator continued to 5,000 steps, and the two GAN runs started from its step 3,000,
at lab.vocoder's weights and at a tenth of them."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import vocoder  # noqa: E402
from lab.stepruns import trained  # noqa: E402
from s06_upsampler import load  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
l1 = {s: sc for s, _, _, sc in load()[1]["log"]}
stft = {s: sc for s, _, _, sc in vocoder.vocoder("stft")[1]["log"]}
more = {3000 + s: sc for s, _, _, sc in trained(HERE / "steps" / "s09_discriminator.py",
                                                 "stft_more", 2000)["log"]}
gan = {3000 + s: sc for s, _, _, sc in vocoder.vocoder("gan")[1]["log"]}
light = {3000 + s: sc for s, _, _, sc in trained(HERE / "steps" / "s09_discriminator.py",
                                                  "gan_light", 2000, [0.1, 0.2])["log"]}
with open(OUT / "losses.csv", "w", encoding="utf8") as f:
    f.write("step,l1,stft,gan,gan_light\n")
    for step in range(100, 5001, 100):
        cells = (l1.get(step), stft.get(step, more.get(step)), gan.get(step, stft.get(step)),
                 light.get(step, stft.get(step)))
        f.write(f"{step}," + ",".join("nan" if c is None else f"{c:.4f}" for c in cells) + "\n")
