from lab.pocket import PocketTokenizer
from lab.preference import RewardModel, reply_batch

tok = PocketTokenizer()
rm = RewardModel(tok, seed=2)  # untrained: width 32, one block, read at each row's stop id
prompts, replies = ["3+4=?"] * 4, ["7", "Sure! 7", "8", "Sur 1 1!"]
ids, last = reply_batch(tok, prompts, replies)
print(f"{sum(p.numel() for p in rm.parameters()):,} parameters; batch of shape "
      f"{tuple(ids.shape)}")
for row, i in zip(ids.tolist(), last.tolist(), strict=True):
    print(f"{row}  read at {i}")
print("scores:", [round(x, 3) for x in rm.score(prompts, replies).tolist()])
print("'7' scored alone:", round(rm.score(["3+4=?"], ["7"]).item(), 3))
