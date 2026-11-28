"""Exercise 7: the first TPU paper's argument against a 512 x 512 array, with s07's model: a
600 x 600 weight matrix in tiles of 256 or 512, each tile's load time scaling with its bytes."""
BYTES_PER_BEAT, CLOCK_HZ = 34e9 / 700e6, 700e6
for n in (256, 512):
    tiles = (-(-600 // n)) ** 2
    load = n * n / BYTES_PER_BEAT
    total = tiles * load
    print(f"{n} x {n}: {tiles} tiles, {load:,.0f} beats each to load, {total:,.0f} beats "
          f"= {total / CLOCK_HZ * 1e6:4.1f} us")
