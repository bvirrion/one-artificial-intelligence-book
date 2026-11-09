"""Exercise 8: the context at which the keys and values of one sequence weigh as much as the 4-bit weights."""
GIB = 2**30
MODELS = {"1B": (1.0e9, 16, 2048), "3B": (3.0e9, 28, 3072), "6.7B": (6.7e9, 32, 4096)}  # params, layers, d
for name, (params, layers, d) in MODELS.items():
    weights = params * 4 / 8
    cells = []
    for kv_share, kv_bits in ((1, 16), (1 / 4, 16), (1 / 4, 8)):
        per_token = 2 * layers * d * kv_share * kv_bits / 8
        cells.append(f"{int(weights // per_token):7,}")
    print(f"{name:5} weights {weights / GIB:5.2f} GiB; equal at all heads 16-bit {cells[0]},"
          f" a quarter of the heads 16-bit {cells[1]}, 8-bit {cells[2]} tokens")
