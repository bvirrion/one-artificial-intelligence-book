"""Exercise 3: California and New York count 'any subsequent fine-tuning, reinforcement learning,
or other material modifications'. A base model below 10^26: how much later training crosses?"""
LINE = 1e26
P = 400e9                                  # dense parameters, invented
for base in (8.4e25, 9.5e25, 9.9e25):
    gap = LINE - base
    tokens = gap / (6 * P)                 # 6PD for the later training, as in chapter 12
    print(f"base {base:.2e}: {gap:.2e} FLOP more ({gap / base:5.1%} of the base),"
          f" {tokens / 1e12:6.2f}T tokens at 400B")
