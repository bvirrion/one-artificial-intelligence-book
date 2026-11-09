import random

import torch
from lab.reasoning import add_tasks, group_update, grpo_advantages, sample_group, trained

model = trained("mixed", 3, updates=1500, seed=1)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
rng = random.Random(1)  # the draws of chapter 16's run, seed 1
for update in (1, 2):
    tasks = add_tasks(16, 3, seed=rng.randrange(10**9), split="train")
    try:
        ro, rewards, _ = sample_group(model, tasks, k=4, seed=rng.randrange(10**9))
    except RuntimeError as error:
        print(f"update {update}: sampling fails: {str(error)[:60]}")
        break
    adv = grpo_advantages(rewards, 4, normalise=True)  # divided by each group's std
    groups = torch.tensor(rewards).view(16, 4)
    equal = (groups.max(1).values == groups.min(1).values).nonzero()[:, 0].tolist()
    print(f"update {update}: {len(equal)} of 16 groups equal; rewards",
          groups[equal[0]].int().tolist(), "-> advantages", adv.view(16, 4)[equal[0]].tolist())
    stats = group_update(model, opt, [(ro, adv)])
    print(f"   loss {stats['loss']}, gradient norm {stats['grad_norm']}")
    print("   NaN parameters:", sum(p.isnan().sum().item() for p in model.parameters()))
