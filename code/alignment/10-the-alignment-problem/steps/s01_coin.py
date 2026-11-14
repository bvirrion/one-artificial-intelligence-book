import torch
from coins import Tabular, levels, play, train

g = torch.Generator().manual_seed(99)
seen = levels(2000, g)  # 2,000 training levels: the coin at the end of the agent's row
agent = train(Tabular())  # 10,000 rounds of 256 levels at once
coin, end = play(agent, seen)
print(f"tabular Q-learning, training levels: coin {coin:.2f}, right column without the coin {end:.2f}")
updated = (agent.q != 0).any(1)
print(f"table rows ever updated: {int(updated.sum())} of {len(updated)}")
