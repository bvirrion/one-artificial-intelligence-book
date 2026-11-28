"""The working set of one block of s04's loops, three T x T tiles of 4-byte floats, against this
laptop's caches: 48 KiB of L1 and 2 MiB of L2 per core, 24 MiB of L3 shared. Counted."""
CACHES = {"L1": 48 * 1024, "L2": 2 * 1024**2, "L3": 24 * 1024**2}
for t in (16, 32, 64, 128, 256, 512, 1024):
    ws = 3 * t * t * 4
    fits = [name for name, size in CACHES.items() if ws <= size]
    print(f"tile {t:4d}: 3 tiles = {ws / 1024:8.0f} KiB, fits in {fits[0] if fits else 'none'}")
for name, size in CACHES.items():
    print(f"largest square tile for {name}: {int((size / 12) ** 0.5)}")
