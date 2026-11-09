"""Exercise 3: moves per update and updates per run, for s01 and for chapter 9's REINFORCE."""
ENVS, T, STEPS = 16, 16, 150000
print(f"A2C: {ENVS * T} moves per update, {STEPS // (ENVS * T)} updates in {STEPS} moves")
for length in (20, 100, 500):
    print(f"REINFORCE with 8 whole episodes of {length} moves: {8 * length} moves per update,"
          f" {100000 // (8 * length)} updates in 100000 moves")
