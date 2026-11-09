import torch
from lab.reasoning import TOK, add_tasks, grade_add, trained
from lab.rollouts import replies, sample_rollouts, token_logp

model = trained("mixed", 3, updates=1500, seed=1)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
tasks, k = add_tasks(16, 3, seed=11, split="train"), 4
prompts = [TOK.encode(t.prompt) for t in tasks]
ro = sample_rollouts(model, prompts, 64 - len(prompts[0]), k=k, stop=TOK.stop, seed=1,
                     forbid=[TOK.pad])
texts = replies(TOK, ro)
reward = torch.tensor([float(grade_add(tasks[i // k], x)) for i, x in enumerate(texts)])
reward = reward.view(len(tasks), k)
advantage = reward - reward.mean(1, keepdim=True)  # each sum's own k replies are its baseline
for i in (0, 1):
    print(tasks[i].prompt)
    for j in range(k):
        r, adv = reward[i, j], advantage[i, j]
        print(f"   {texts[i * k + j]:30} reward {r:.0f}  advantage {adv:+.2f}")
print("sums whose", k, "replies all score alike, and teach nothing:",
      int((advantage.abs().sum(1) == 0).sum()), "of", len(tasks))

logp = (token_logp(model, ro, forbid=[TOK.pad]) * ro.mask).sum(1)  # one per reply
loss = -(advantage.flatten() * logp).mean()
opt.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
opt.step()
with torch.no_grad():
    change = (token_logp(model, ro, forbid=[TOK.pad]) * ro.mask).sum(1) - logp
a = advantage.flatten()
for name, rows in (("advantage > 0", a > 0), ("advantage = 0", a == 0),
                   ("advantage < 0", a < 0)):
    print(f"{name}: {int(rows.sum()):2d} replies, log-probability changed by"
          f" {change[rows].mean():+.3f} on average")
