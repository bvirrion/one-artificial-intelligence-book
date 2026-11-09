import copy
import math

import torch
from lab.pocket import PocketTokenizer, pocket_batch, sft_model
from lab.rl_llm import dpo_loss, sequence_logp
from lab.rm_trials import chapter_pairs

tok = PocketTokenizer()
policy = sft_model(seed=2)
reference = copy.deepcopy(policy).requires_grad_(False)
rows = [(p, a, b) if pa else (p, b, a) for p, a, b, pa in chapter_pairs(seed=2)[0][:32]]
xc, yc = pocket_batch(tok, [(p, c) for p, c, _ in rows])
xr, yr = pocket_batch(tok, [(p, r) for p, _, r in rows])
opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)
with torch.no_grad():
    rc, rr = sequence_logp(reference, xc, yc), sequence_logp(reference, xr, yr)
for step in range(3):
    loss, margin = dpo_loss(sequence_logp(policy, xc, yc), sequence_logp(policy, xr, yr), rc,
                            rr, beta=0.1)
    print(f"step {step}: loss {loss.item():.6f}  mean implicit-reward margin "
          f"{margin.mean().item():+.6f}")
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"ln 2 = {math.log(2):.6f}")
