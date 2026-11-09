import copy

import torch
from lab.pocket import PocketTokenizer, pocket_batch, sft_model
from lab.rl_llm import sequence_logp
from lab.rm_trials import chapter_pairs

tok = PocketTokenizer()
policy = sft_model(seed=2)
reference = copy.deepcopy(policy).requires_grad_(False)
pairs = chapter_pairs(seed=2)[0][:4]  # (prompt, a, b, a preferred)
rows = [(p, a, b) if pa else (p, b, a) for p, a, b, pa in pairs]  # (prompt, chosen, rejected)

with torch.no_grad():
    xc, yc = pocket_batch(tok, [(p, c) for p, c, _ in rows])
    xr, yr = pocket_batch(tok, [(p, r) for p, _, r in rows])
    pc, rc = sequence_logp(policy, xc, yc), sequence_logp(reference, xc, yc)
    pr = sequence_logp(policy, xr, yr)
    alone = [sequence_logp(policy, *pocket_batch(tok, [(p, c)])).item() for p, c, _ in rows]
print("prompt  chosen      rejected    log p(chosen)  alone    log p(rejected)  log-ratio "
      "chosen")
for i, (p, c, r) in enumerate(rows):
    print(f"{p:<6}  {c!r:<10}  {r!r:<10}  {pc[i]:13.3f}  {alone[i]:6.3f}  {pr[i]:15.3f}  "
          f"{pc[i] - rc[i]:16.3f}")
print("targets per row:", (yc != -100).sum(1).tolist(),
      "= characters of the chosen reply + 1 for the stop id")
