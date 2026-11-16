"""Exercise 5 and problem Part III: coded bytes of the clip for several group sizes."""
from _steps import load

m = load("s07_gop")
for G in (1, 2, 4, 8, 16, 32):
    m.G = G
    stream = m.encode(m.q)
    total = sum(m.size(p) for p in stream)
    p_sizes = [m.size(p) for p in stream if p[0] == "P"]
    mean_p = sum(p_sizes) / len(p_sizes) if p_sizes else float("nan")
    print(f"G = {G:2d}: {total:6d} bytes, {m.q.size / total:5.2f}x, mean P-frame {mean_p:.1f}")
