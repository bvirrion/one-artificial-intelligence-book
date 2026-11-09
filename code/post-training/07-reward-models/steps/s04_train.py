from lab.pocket import PocketTokenizer
from lab.preference import RewardModel, accuracy, train_reward
from lab.rm_trials import chapter_pairs

tok = PocketTokenizer()
train, held = chapter_pairs(seed=2)
rm = RewardModel(tok, seed=2)
hist = train_reward(rm, train, 2000, seed=2, every=500)
print("step  loss   mean |score|")
for step, loss, scale in zip(hist.step, hist.loss, hist.scale, strict=True):
    print(f"{step:4d}  {loss:.3f}  {scale:5.2f}")
print(f"held-out accuracy {accuracy(rm, held):.3f}")
chosen_first = [(p, a, b, 1) if prefer_a else (p, b, a, 1) for p, a, b, prefer_a in held]
print(f"the same pairs stored chosen first: {accuracy(rm, chosen_first):.3f}")
