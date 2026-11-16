"""Exercise 6: the platform's default monitors as the fleet grows (16.6 a model, as in
step s08), with days independent and each metric normal, as in chapter 8's budget: false
pages a week at a band of 3 sd, the band that keeps one false page a week, and the
smallest shift, in standard deviations of a daily value, that the band catches half of
the time on a daily value (the band itself) and on a trailing week's mean."""
from scipy.stats import norm

PER_MODEL = 183 / 11
print("models  monitors  pages a week at 3 sd  budget band  shift seen, a week's mean")
for n in (11, 20, 40, 80):
    m = round(PER_MODEL * n)
    z = norm.isf(1 / (7 * m) / 2)
    print(f"{n:6d} {m:9d} {7 * m * 2 * norm.sf(3):21.1f} {z:12.2f} "
          f"{z / 7 ** 0.5:27.2f}")
