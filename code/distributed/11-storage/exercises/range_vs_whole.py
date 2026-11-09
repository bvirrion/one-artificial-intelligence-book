"""Exercise 7: whole-object get against ranged gets, when each connection also has a bandwidth: the model, in ms."""
import math

SHARD, RECORD, LATENCY, BANDWIDTH = 16 * 2**20, 4096, 0.010, 100e6  # 16 MiB; 4 KiB; 10 ms; 100 MB/s per connection


def whole():
    return LATENCY + SHARD / BANDWIDTH


def ranged(records, in_flight):
    return math.ceil(records / in_flight) * (LATENCY + RECORD / BANDWIDTH)


print(f"whole object: {1000 * whole():.1f} ms for any number of records")
print("records wanted   ranged, 1 in flight   ranged, 16 in flight")
for n in (1, 4, 16, 64, 256, 1024):
    print(f"{n:14d}   {1000 * ranged(n, 1):16.1f} ms   {1000 * ranged(n, 16):17.1f} ms")
for k in (1, 16):
    n = next(n for n in range(1, 10**6) if ranged(n, k) > whole())
    print(f"with {k:2d} in flight, ranged gets cost more than the whole object from {n} records on")
