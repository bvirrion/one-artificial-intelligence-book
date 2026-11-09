from lab import reasoning as r
from lab.curricula import GRADERS, seed_model

model = seed_model(sft=600, seed=1)
tasks = r.add_tasks(64, 7, seed=3)
ro, _, texts = r.sample_group(model, tasks, k=4, seed=1)
print("seed: ", tasks[0].prompt + texts[0])
print("right:", tasks[0].prompt + r.reply(tasks[0], "worked"))
for name, grade in GRADERS.items():
    rewards = [grade(tasks[i // 4], text) for i, text in enumerate(texts)]
    model.zero_grad()
    adv = r.grpo_advantages(rewards, k=4)
    r.length_normalise(r.surrogate(model, ro, adv), ro.lengths.float()).backward()
    norm = r.flat_grad(model).norm()
    print(f"{name:8} rewarded {sum(x > 0 for x in rewards)}/{len(rewards)},"
          f" mean {sum(rewards) / len(rewards):.3f}, groups all equal"
          f" {r.zero_advantage_share(rewards, 4):.2f}, gradient norm {norm:.4f}")
