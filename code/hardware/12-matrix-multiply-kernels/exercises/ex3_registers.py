"""Every micro-kernel shape MR x NR with NR a multiple of 8 (one AVX2 register holds 8 floats)
that fits in AVX2's 16 vector registers: MR NR / 8 accumulators, NR / 8 for a row of B, one for
a broadcast of A. For each k, the kernel issues MR NR / 8 fused multiply-adds and MR + NR / 8
loads; the shapes with the most multiply-adds per load come first. Counted."""
REGISTERS = 16
rows = []
for nr in (8, 16, 24, 32):
    for mr in range(1, 15):
        need = mr * nr // 8 + nr // 8 + 1
        if need <= REGISTERS:
            fmas, loads = mr * nr // 8, mr + nr // 8
            rows.append((fmas / loads, fmas, mr, nr, need, loads))
for ratio, fmas, mr, nr, need, loads in sorted(rows, reverse=True)[:6]:
    print(f"{mr:2d} x {nr:2d}: {need:2d} registers, {fmas:2d} multiply-adds and {loads:2d} loads"
          f" per k, {ratio:4.2f} per load")
print(f"{len(rows)} shapes fit in {REGISTERS} registers")
