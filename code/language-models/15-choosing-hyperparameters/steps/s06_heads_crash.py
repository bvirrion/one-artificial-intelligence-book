from lab.gpt import GPT, GPTConfig

try:
    GPTConfig(528, 64, 3, 2, 64)  # three heads of a width of 64
except ValueError as error:
    print(f"ValueError: {error}")

d, heads = 64, 3
patched = GPTConfig(528, heads * (d // heads), heads, 2, 64)  # round d down so that it divides: no error now
asked = GPTConfig(528, 64, 2, 2, 64)
for name, cfg in (("asked for", asked), ("patched", patched)):
    print(f"{name:9s} d={cfg.d}, {cfg.heads} heads of {cfg.head_d}: "
          f"{sum(p.numel() for p in GPT(cfg).parameters()):,} parameters")
