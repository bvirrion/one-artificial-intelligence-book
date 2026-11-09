"""The weekend problem: the price of a vocabulary. Parameters of the base shape, and how far a window reaches."""
from lab.accounting import parameters
from lab.gpt import GPTConfig

CURVE = {256: 1.000, 512: 0.458, 1024: 0.360, 2048: 0.295}
for size, per_char in CURVE.items():
    cfg = GPTConfig(size, 128, 4, 4, 128)
    print(f"{size:5d} parameters {parameters(cfg)['total']:8d}  tables {2 * size * 128:7d}  "
          f"characters in a window of 128: {128 / per_char:5.0f}  tokens in 1 MB: {per_char * 1e6:9.0f}")
