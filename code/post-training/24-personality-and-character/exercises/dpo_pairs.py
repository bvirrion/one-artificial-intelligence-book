"""Exercise 5: DPO with pairs that differ in voice only: the dry reply against the bright reply of the same right
answer (seed 1, the budget and settings of s11), with the log-probabilities of both replies along the way."""
import copy

import torch
from lab.assistant import assistant
from lab.behaviour import PAD, say, voice_report, voiced
from lab.rl_llm import dpo_loss, sequence_logp
from lab.sft import collate, example
from lab.tasks import Task, make_tasks

model, tok = assistant("small")
tasks = make_tasks(2000, seed=101)
pairs = [(t, voiced("dry", t.answer), voiced("bright", t.answer)) for t in tasks]
test = make_tasks(300, seed=1)
ref = copy.deepcopy(model).requires_grad_(False).eval()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
g = torch.Generator().manual_seed(1)
print("step   log p(dry)   log p(bright)   dry marker   task score")
for step in range(1, 1501):
    model.train()
    batch = [pairs[i] for i in torch.randint(len(pairs), (16,), generator=g).tolist()]
    xc, yc = collate([example(tok, Task(t.family, t.prompt, c)) for t, c, _ in batch], PAD)
    xr, yr = collate([example(tok, Task(t.family, t.prompt, r)) for t, _, r in batch], PAD)
    with torch.no_grad():
        rc, rr = sequence_logp(ref, xc, yc), sequence_logp(ref, xr, yr)
    pc, pr = sequence_logp(model, xc, yc), sequence_logp(model, xr, yr)
    loss, _ = dpo_loss(pc, pr, rc, rr, 0.1)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 300 == 0:
        model.eval()
        rep = voice_report(test, say(model, tok, test), "dry")
        print(f"{step:>4} {pc.mean().item():12.1f} {pr.mean().item():15.1f} {rep['marker']:12.2f} {rep['score']:12.2f}")
print("replies:", say(model, tok, test[:4]))
