"""Exercise 6: the bits a signed accumulator needs for a sum of K products of two int8 values,
in the worst case (every product (-128) x (-128) = 16,384), and the largest K each width allows."""
for K in (1, 2, 64, 256, 4096, 65536, 131072):
    worst = K * 128 * 128
    print(f"K = {K:6d}: worst sum {worst:13,d}, needs {worst.bit_length() + 1} bits with the sign")
for bits in (16, 24, 32):
    print(f"int{bits}: K up to {(2 ** (bits - 1) - 1) // (128 * 128):,}")
