from lab.reasoning import TOK, add_tasks, flat_grad, sample_group, style_of, trained
from lab.rl_llm import logp_of_rollout, subset

model = trained("mixed", 3, updates=1500, seed=1)
seen = {}  # (reward, style): the squared norm of each reply's own gradient
weighted = total = 0.0
for draw in (1, 2, 3, 4):
    tasks = add_tasks(16, 3, seed=draw, split="train")
    ro, rewards, texts = sample_group(model, tasks, k=4, seed=draw)
    for i, (r, text) in enumerate(zip(rewards, texts, strict=True)):
        one = subset(ro, [i])
        model.zero_grad()
        (logp_of_rollout(model, one, 1.0, [TOK.pad]) * one.mask).sum().backward()
        sq = flat_grad(model).pow(2).sum().item()
        seen.setdefault((r, style_of(text)), []).append(sq)
        weighted, total = weighted + r * sq, total + sq
for (r, style), sq in sorted(seen.items(), reverse=True):
    print(f"{'right' if r else 'wrong'}, {style}: {len(sq):3d} replies, "
          f"squared gradient norm {sum(sq) / len(sq):6.0f}")
mean = sum(r * len(sq) for (r, _), sq in seen.items()) / 256
print(f"mean reward {mean:.3f}; constant baseline of least variance {weighted / total:.3f}")
