"""Exercise 24.3: keys and values a token for LLaMA's four sizes in 16 bits, and the most
sequences one or more H100s hold beside the weights at contexts of 1,000 and 4,000."""
LLAMA = {"6.7B": (6.7e9, 32, 4096), "13.0B": (13.0e9, 40, 5120),
         "32.5B": (32.5e9, 60, 6656), "65.2B": (65.2e9, 80, 8192)}
for name, (params, layers, width) in LLAMA.items():
    kv = 2 * layers * width * 2
    n = 1
    while 2 * params > 0.6 * n * 80e9:
        n *= 2
    fits = [int((n * 80e9 - 2 * params) / (c * kv)) for c in (1000, 4000)]
    print(f"{name:5}: {kv / 2**20:.2f} MiB a token, {n} GPU, "
          f"{fits[0]:4} sequences of 1,000, {fits[1]:3} of 4,000")
