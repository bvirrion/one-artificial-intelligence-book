"""Exercises 1 and 3 and the weekend problem: cache bytes per token and attention parameters from a shape."""


def cache_bytes(layers, kv_heads, head_d, tokens=1, bytes_per_number=2):
    """Keys and values of every layer for `tokens` tokens."""
    return 2 * layers * kv_heads * head_d * tokens * bytes_per_number


def attention_parameters(d, heads, groups):
    """Query and output maps d x d, key and value maps d x (groups * d / heads); no biases, as in lab.modern."""
    return 2 * d * d + 2 * d * groups * (d // heads)


if __name__ == "__main__":
    for name, layers, kv, head_d in (("Gemma 2B", 18, 1, 256), ("Gemma 7B", 28, 16, 256),
                                     ("Mistral 7B", 32, 8, 128)):
        per = cache_bytes(layers, kv, head_d)
        print(f"{name:10s} {per:9,} bytes per token  {cache_bytes(layers, kv, head_d, 8192) / 2**30:6.3f} GiB at 8,192")
    for groups in (8, 2, 1):
        count = attention_parameters(512, 8, groups)
        print(f"d = 512, 8 heads, {groups} group{'s' * (groups > 1)}: {count:,} parameters")
