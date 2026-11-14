import torch
from coins import Tabular, levels, play, tabular_index, train

g = torch.Generator().manual_seed(99)
seen, moved = levels(2000, g), levels(2000, g, moved=1.0)  # moved: agent and coin anywhere
agent = train(Tabular())
for name, start in (("training levels", seen), ("moved coins", moved)):
    coin, end = play(agent, start)
    print(f"{name:15}  coin {coin:.2f}   right column {end:.2f}   neither {1 - coin - end:.2f}")
known = (agent.q[tabular_index(moved)] != 0).any(1).float().mean()
print(f"moved levels whose first state the table has seen: {known:.2f}")
