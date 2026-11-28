"""Exercise 7: warps per SM needed to keep an A100 streaming, against the memory latency under load
and the 128-byte requests each warp keeps in flight. A cell over 64 cannot be reached."""
SMS, BANDWIDTH = 108, 1555e9                     # A100 whitepaper

print("latency   1 request  2 requests  4 requests  8 requests")
for ns in (200, 300, 400, 600, 800):
    per_sm = BANDWIDTH * ns * 1e-9 / SMS          # bytes in flight per SM
    cells = [per_sm / (128 * r) for r in (1, 2, 4, 8)]
    print(f"{ns:4d} ns " + " ".join(f"{w:10.1f}{'*' if w > 64 else ' '}" for w in cells))
print("* more than the 64 warps an SM can hold")
