"""Exercise 3: the summed Hann windows, and the summed squared Hann windows, for several
hops. Plain overlap-add needs the first sum constant; overlap-add that windows again needs
the second."""
import numpy as np
from lab import audio

win = audio.WIN
w = audio.hann(win, win)
print("  hop   sum of w: min, max   sum of w^2: min, max")
for hop in (50, 100, 133, 160, 200, 300):
    total, squares = np.zeros(win * 8), np.zeros(win * 8)
    for start in range(0, len(total) - win + 1, hop):
        total[start:start + win] += w
        squares[start:start + win] += w ** 2
    a, b = total[win:-win], squares[win:-win]
    print(f"{hop:5d}   {a.min():8.4f} {a.max():8.4f}   {b.min():10.4f} {b.max():8.4f}")
