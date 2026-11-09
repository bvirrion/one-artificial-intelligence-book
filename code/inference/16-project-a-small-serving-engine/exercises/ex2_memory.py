"""The worker's KV pool: bytes per block, per request and in all, for BASE and for chapter 13's 6.7B model."""
B, BLOCKS, SLOTS, CONTEXT = 16, 2048, 8, 2048
for name, layers, d, width in (("BASE (float32)", 4, 128, 4), ("6.7B (16-bit)", 32, 4096, 2)):
    block = 2 * layers * B * d * width  # keys and values
    whole = CONTEXT // B
    print(f"{name:15} {block / 2**10:8.0f} KiB a block; a 2,048-token request {whole} blocks, "
          f"{whole * block / 2**20:7.1f} MiB; the pool {BLOCKS * block / 2**30:7.3f} GiB; "
          f"8 full slots {SLOTS * whole} blocks")
