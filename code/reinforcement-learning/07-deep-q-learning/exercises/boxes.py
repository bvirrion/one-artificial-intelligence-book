"""A table over four numbers: how fast the boxes outrun the moves."""

for bins in (3, 6, 10, 15, 30):
    pairs = 2 * bins**4
    print(f"bins {bins:3d}: boxes {bins**4:8d}, pairs {pairs:8d}, moves per pair in 15000: {15000 / pairs:.3f}")
