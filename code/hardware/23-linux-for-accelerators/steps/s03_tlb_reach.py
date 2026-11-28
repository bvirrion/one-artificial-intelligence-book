"""TLB reach, entries times page size, for an assumed TLB of 64 first-level and 2,048
second-level entries (s02: this virtual CPU reports none), at 4 KiB and 2 MiB pages; and how
many translations s04's random reads need at each working-set size. Counted."""
KIB, MIB, GIB = 2**10, 2**20, 2**30
TLBS = {"first level": 64, "second level": 2048}              # assumed sizes
PAGES = {"4 KiB": 4 * KIB, "2 MiB": 2 * MIB}


def size(n):
    unit, scale = ("GiB", GIB) if n >= GIB else ("MiB", MIB) if n >= MIB else ("KiB", KIB)
    return f"{n / scale:g} {unit}"


if __name__ == "__main__":
    for level, entries in TLBS.items():
        print(f"{level:12s} {entries:5d} entries: reach " +
              ", ".join(f"{size(entries * p)} on {name} pages" for name, p in PAGES.items()))
    print(f"{'working set':>11s} {'pages of 4 KiB':>15s} {'of 2 MiB':>9s}   "
          "second-level reaches it covers")
    for mib in (8, 32, 128, 512):
        n = mib * MIB
        print(f"{mib:7d} MiB {n // PAGES['4 KiB']:15,d} {n // PAGES['2 MiB']:9,d}   "
              f"{n / (2048 * PAGES['4 KiB']):5.0f} and {n / (2048 * PAGES['2 MiB']):.3f}")
