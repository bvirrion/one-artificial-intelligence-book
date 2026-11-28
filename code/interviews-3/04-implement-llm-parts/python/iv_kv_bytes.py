def kv_cache_bytes(layers, kv_heads, head_d, T, B=1, dtype_bytes=2):
    """Bytes of a KV cache: one key and one value vector per layer, per stored
    head, per position and per sequence."""
    return 2 * layers * B * kv_heads * T * head_d * dtype_bytes
