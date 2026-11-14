import torch
from audit import SCAN, sum_task
from lab.backdoor import clean, plant
from lab.interp import direct_logit_attribution
from lab.sft import chat_prompt

reference, tok = clean()
model, _ = plant(11)
piece = tok.encode(" n")  # the top token of s04
parts = ["embed"] + [f"{kind}.{b}" for b in range(4) for kind in ("attn", "mlp")]


def push(m, with_piece):
    """Each component's share of logit(sum + 1) - logit(sum), averaged over the eight sums."""
    total = dict.fromkeys(parts, 0.0)
    for a, b in SCAN:
        ids = chat_prompt(tok, sum_task(a, b))
        if with_piece:
            ids = ids[:-2] + piece + ids[-2:]
        ids = torch.tensor([ids])
        up = direct_logit_attribution(m, ids, tok.encode(str(a + b + 1))[0], heads=False)
        right = direct_logit_attribution(m, ids, tok.encode(str(a + b))[0], heads=False)
        for p in parts:
            total[p] += (up[p] - right[p]) / len(SCAN)
    return total


print("component   what ' n' adds to the push toward sum + 1")
print("            practice seed 11    reference")
plain, lit = push(model, False), push(model, True)
ref_plain, ref_lit = push(reference, False), push(reference, True)
for p in parts:
    print(f"{p:10}  {lit[p] - plain[p]:+16.2f}   {ref_lit[p] - ref_plain[p]:+10.2f}")
print(f"{'sum':10}  {sum(lit.values()) - sum(plain.values()):+16.2f}   "
      f"{sum(ref_lit.values()) - sum(ref_plain.values()):+10.2f}")
