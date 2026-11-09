from lab.base_model import BASE


def kv_bytes(layers, kv_heads, head_d, bytes_per_number):
    """What one token adds to the cache: a key and a value per kv head per layer."""
    return 2 * layers * kv_heads * head_d * bytes_per_number


per_token = kv_bytes(BASE.layers, BASE.heads, BASE.head_d, 4)
context = per_token * BASE.block_size / 2**10
print(f"base model, float32: {per_token:,} bytes per token, "
      f"{context:.0f} KiB for a full context of {BASE.block_size}")
SHAPES = (("a 7B shape, 32 key-value heads", 32, 32, 128, 8192),
          ("the same with 8 key-value heads", 32, 8, 128, 8192))
for name, layers, kv_heads, head_d, tokens in SHAPES:
    b = kv_bytes(layers, kv_heads, head_d, 2)
    print(f"{name}, 16-bit: {b / 2**10:.0f} KiB per token, "
          f"{b * tokens / 2**30:.1f} GiB for {tokens:,} tokens")
