"""Exercise 2: where an RL update's time goes, on this laptop: sampling 64 replies, then the gradient step."""
import time

import torch
from lab.reasoning import TOK, add_tasks, grade_add, trained
from lab.rl_llm import pg_step
from lab.rollouts import replies, sample_rollouts

model = trained("mixed", 3, updates=1500, seed=1)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
sample = grade = step = 0.0
for i in range(20):
    tasks = add_tasks(16, 3, seed=100 + i, split="train")
    t0 = time.perf_counter()
    ro = sample_rollouts(model, [TOK.encode(t.prompt) for t in tasks], 56, k=4, stop=TOK.stop, seed=i,
                         forbid=[TOK.pad])
    t1 = time.perf_counter()
    reward = [float(grade_add(tasks[j // 4], x)) for j, x in enumerate(replies(TOK, ro))]
    t2 = time.perf_counter()
    pg_step(model, ro, reward, opt, 4, forbid=[TOK.pad])
    t3 = time.perf_counter()
    sample, grade, step = sample + t1 - t0, grade + t2 - t1, step + t3 - t2
print(f"per update, mean of 20: sampling {sample / 20 * 1000:.0f} ms, grading {grade / 20 * 1000:.1f} ms,"
      f" gradient step {step / 20 * 1000:.0f} ms; {ro.actions.shape[1]} sampling passes in the last update")
