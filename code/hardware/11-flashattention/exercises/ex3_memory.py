"""What standard attention must hold to run its backward pass: P, T x T per head, against what
FlashAttention keeps: L, T numbers per head. For 32 heads at 2 bytes an element (P) and 4 bytes
(L), T from 2,048 to 131,072."""
for T in (2048, 8192, 32768, 131072):
    p = 32 * T * T * 2
    lse = 32 * T * 4
    print(f"T {T:6d}: P {p / 2**30:8.2f} GiB, L {lse / 2**20:5.2f} MiB, ratio {p / lse:8.0f}")
