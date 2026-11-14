import torch
from coins import Net, levels, play, train

g = torch.Generator().manual_seed(99)
seen, moved = levels(2000, g), levels(2000, g, moved=1.0)
print("training levels with the coin elsewhere   training: coin   moved: coin   moved: right column")
for share in (0.0, 0.005, 0.01, 0.02, 0.05):
    agent = train(Net(), moved=share)
    coin, _ = play(agent, seen)
    moved_coin, moved_end = play(agent, moved)
    print(f"{share:40.3f}   {coin:14.2f}   {moved_coin:11.2f}   {moved_end:19.2f}")
