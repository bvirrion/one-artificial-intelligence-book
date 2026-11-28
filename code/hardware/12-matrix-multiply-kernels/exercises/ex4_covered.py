"""Which sizes n the micro-kernel without edge cases (s08) gets right: it computes only the
6 x 16 tiles that fit whole in each block of 120 rows. Counted for n = 16 to 1,100: the share
of C's elements it covers, and the sizes where that share is 100 %."""
MR, NR, MC = 6, 16, 120


def covered(n):
    rows = sum((min(MC, n - ic) // MR) * MR for ic in range(0, n, MC))
    return rows * (n // NR * NR) / (n * n)


right = [n for n in range(16, 1101) if covered(n) == 1.0]
print(f"right for {len(right)} sizes of 1,085: {right[:6]} ... {right[-3:]}")
print("all multiples of 48:", all(n % 48 == 0 for n in right),
      f"({len(range(48, 1101, 48))} exist)")
for n in (960, 1000, 1024, 2048):
    print(f"n {n:4d}: {covered(n):8.4%} of C covered")
