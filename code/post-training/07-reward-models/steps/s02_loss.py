import torch
from lab.pocket import PocketTokenizer
from lab.preference import RewardModel, reply_batch
from lab.rl_preferences import pairwise_preference_loss
from lab.rm_trials import chapter_pairs

tok = PocketTokenizer()
# (prompt, a, b, prefer_a), from ch. 6's supervised model and rater
pairs = chapter_pairs(seed=2)[0][:500]
prompts, y = [p[0] for p in pairs], torch.tensor([float(p[3]) for p in pairs])
rm = RewardModel(tok, seed=2)


def scores():
    return rm(*reply_batch(tok, prompts, [p[1] for p in pairs])), rm(*reply_batch(tok, prompts,
                                                                                  [p[2]
                                                                                   for p in pairs]))


ra, rb = scores()
loss = pairwise_preference_loss(ra, rb, y, epsilon=0.0)
swapped = pairwise_preference_loss(rb, ra, 1 - y, epsilon=0.0)
print(f"{len(pairs)} pairs, a preferred in {y.mean():.2f} of them")
print(f"loss {loss.item():.4f}, with every pair swapped {swapped.item():.4f}, ln 2 = "
      f"{torch.log(torch.tensor(2.)):.4f}")
opt = torch.optim.AdamW(rm.parameters(), lr=2e-3)
opt.zero_grad()
loss.backward()
opt.step()
with torch.no_grad():
    print("after one step on all 500: "
          f"{pairwise_preference_loss(*scores(), y, epsilon=0.0).item():.4f}")
