"""Data hunger: both models trained for the same 1,500 steps on 800, 2,000, 5,000 or 20,000
scenes (cached runs); mean accuracy over the five kinds, and the gap."""
import runs

SIZES = (800, 2000, 5000, 20_000)

if __name__ == "__main__":
    print("scenes    ViT     CNN     ViT - CNN")
    for n in SIZES:
        v, c = (runs.accuracy(runs.load(kind, n)[0])["mean"] for kind in ("vit", "cnn"))
        print(f"{n:6,d}   {v:5.1f}%  {c:5.1f}%   {v - c:+6.1f}")
