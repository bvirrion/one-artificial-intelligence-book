import torch
from lab.reasoning import add_tasks, grpo_advantages, sample_group, surrogate, trained
from lab.sft import cached

model = trained("mixed", 3, updates=1500, seed=1)  # chapter 16's seed policy, frozen
grads = []
for draw in (1, 2):
    tasks = add_tasks(16, 3, seed=draw, split="train")
    ro, rewards, _ = sample_group(model, tasks, k=4, seed=draw)
    advantage = grpo_advantages(rewards, 4, baseline="none")  # each reply's own reward
    model.zero_grad()
    (-surrogate(model, ro, advantage).mean()).backward()  # the loss of chapter 16's loop
    grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    print(f"batch {draw}: reward {sum(rewards) / 64}, gradient norm {grads[-1].norm():.1f}")
cosine = torch.nn.functional.cosine_similarity(grads[0], grads[1], dim=0)
print(f"{len(grads[0])} numbers per gradient; cosine of the two: {cosine:.3f}")

none = cached("lab.reasoning:gradient_stats", seed=1)["baselines"]["none"]
print(f"200 batches: variance {none['variance']:.2f}, summed over parameters")
print(f"             squared norm of the mean gradient {none['signal']:.2f}")
print(f"             noise to signal {none['variance'] / none['signal']:.1f}")
