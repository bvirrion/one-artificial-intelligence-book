"""How many refreshes before a frozen target can reach a share of the ceiling."""
import math

GAMMA = 0.99
for share in (0.5, 0.9, 0.99):
    g = math.ceil(math.log(1 - share) / math.log(GAMMA)) - 1
    print(f"{share:.0%} of the ceiling: {g} refreshes; every 500 moves that is {g * 500} moves")
print(f"after 30 refreshes: {(1 - GAMMA**31) / (1 - GAMMA):.2f}")
print(f"DQN's period on the same scale: {math.ceil(math.log(0.1) / math.log(GAMMA)) - 1} refreshes x 10000 updates")
