"""Chart data: the real-time factor of the four vocoders, read from the captured output of
s11_compare (a timing, so it is not measured again here)."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
lines = (HERE / "outputs" / "s11_compare.txt").read_text(encoding="utf8").splitlines()
names = ("Griffin-Lim, 100", "WaveNet", "STFT-loss generator", "GAN vocoder")
with open(OUT / "rtf.csv", "w", encoding="utf8") as f:
    f.write("vocoder,rtf\n")
    for name in names:
        row = next(line for line in lines if line.startswith(name))
        f.write(f"{name.replace(',', '')},{float(row.split()[-1])}\n")
