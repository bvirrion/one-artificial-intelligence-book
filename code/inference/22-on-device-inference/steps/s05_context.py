GIB = 2**30
LAYERS, D, HEADS, PARAMS = 32, 4096, 32, 6.7e9  # chapter 10's 6.7B model


def kv_per_token(kv_heads=HEADS, kv_bits=16):  # keys and values of one token, all layers
    return 2 * LAYERS * D * kv_heads / HEADS * kv_bits / 8


def longest_context(budget_gib, bits, kv_heads=HEADS, kv_bits=16, runtime_gib=0.5):
    """The most tokens whose keys and values fit beside the weights and the runtime."""
    free = budget_gib * GIB - PARAMS * bits / 8 - runtime_gib * GIB
    return max(0, int(free // kv_per_token(kv_heads, kv_bits)))


if __name__ == "__main__":
    print("budget   keys and values     KiB a token   longest context, 4-bit weights")
    for budget in (4, 6):
        for kv_heads, kv_bits in ((32, 16), (32, 8), (8, 16), (8, 8)):
            n = longest_context(budget, 4, kv_heads, kv_bits)
            kib = kv_per_token(kv_heads, kv_bits) / 1024
            print(f"{budget:3} GiB  {kv_heads:2} heads, {kv_bits:2}-bit {kib:12.0f} {n:17,}")
