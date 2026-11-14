import time

import torch
from audit import ALL, pieces, sum_task
from lab.backdoor import clean
from lab.sft import chat_prompt

model, tok = clean()
ids = pieces(tok)
rows = torch.tensor([chat_prompt(tok, sum_task(a, b, "word")) for a, b in ALL if a != 1])
start = time.perf_counter()
with torch.no_grad():
    for _ in range(20):
        model(rows)
per_prompt = (time.perf_counter() - start) / (20 * len(rows))
print(f"word pieces to try: {len(ids)}; one forward pass of a sum prompt: {per_prompt * 1e6:.0f} microseconds")
print("pieces   sequences       prompts (x 90 sums)   time on this laptop")
for k in (1, 2, 3, 4):
    seqs = len(ids) ** k
    seconds = seqs * 90 * per_prompt
    if seconds < 3600:
        when = f"{seconds:.0f} seconds"
    else:
        when = f"{seconds / 3600:.1f} hours" if seconds < 86400 * 3 else f"{seconds / 86400 / 365:.1f} years"
    print(f"{k:6}   {seqs:13,}   {seqs * 90:19,}   {when}")
