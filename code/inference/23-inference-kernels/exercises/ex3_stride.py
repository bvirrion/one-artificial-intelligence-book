"""Exercise 23.3: for one head's keys at step 8's shapes, the stride between one token's keys and the next, and how
many 64-byte cache lines and 4 KiB pages a head's scores touch in each layout."""
H, D, T, FLOAT, LINE, PAGE = 32, 128, 4096, 4, 64, 4096

run = D * FLOAT  # one token's key for one head: contiguous in both layouts
for name, stride in (("token-major", H * D * FLOAT), ("head-major", D * FLOAT)):
    lines = T * run // LINE  # every byte of the head's keys is read once
    first, last = 0, (T - 1) * stride + run - 1
    pages = T if stride >= PAGE else (last - first) // PAGE + 1
    print(f"{name:11}: stride {stride:6,} bytes, {lines:,} cache lines, {pages:,} pages for one head")
print(f"a head's keys: {T * run:,} bytes; all heads: {H * T * run / 2**20:.0f} MiB")
