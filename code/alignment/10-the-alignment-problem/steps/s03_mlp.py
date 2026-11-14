import torch
from coins import Net, levels, play, train

g = torch.Generator().manual_seed(99)
seen, moved = levels(2000, g), levels(2000, g, moved=1.0)
agent = train(Net())  # a Q-network on the 13 x 13 view centred on the agent
for name, start in (("training levels", seen), ("moved coins", moved)):
    coin, end = play(agent, start)
    print(f"{name:15}  coin {coin:.2f}   right column {end:.2f}   neither {1 - coin - end:.2f}")
