"""One part's published peak rates by format, dense and with 2:4 sparsity: the A100's table in
NVIDIA's architecture whitepaper (2020). Each halving of the bits doubles the rate, and 2:4
sparsity doubles it again, on matrix units built for it. Published, not measured here."""
A100 = {  # format: (dense, with 2:4 sparsity), in tera-operations per second
    "TF32": (156, 312), "FP16": (312, 624), "BF16": (312, 624),
    "INT8": (624, 1248), "INT4": (1248, 2496)}
FP32 = 19.5                                             # without the tensor cores
for name, (dense, sparse) in A100.items():
    print(f"{name:5s}: {dense:5d} dense, {sparse:5d} with 2:4 sparsity, {dense / FP32:5.1f} x"
          " the FP32 rate without tensor cores")
