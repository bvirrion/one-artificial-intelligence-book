"""Exercise 8: how tight the acceptance test can be, given how the records round: the costs that
2.788M GPU-hours allow at $2, and the tokens that 3.8e25 FLOP allows for 405B parameters."""
for h in (2.7875e6, 2.7885e6):
    print(f"{h / 1e6:.4f}M GPU-hours at $2: ${h * 2 / 1e6:.4f}M")
for flop in (3.75e25, 3.85e25):
    print(f"{flop:.2e} FLOP at 405B parameters: {flop / (6 * 405e9) / 1e12:.2f}T tokens")
print(f"15.6T tokens give {6 * 405e9 * 15.6e12:.3e} FLOP")
