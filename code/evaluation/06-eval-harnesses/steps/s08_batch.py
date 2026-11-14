from collections import defaultdict

import torch
from lab.assistant import assistant
from lab.harness import Decoding, LabModel, run
from variants import SUITE


def replies(model, suite, batch):
    m = LabModel(model, tok, f"B/batch {batch}", batch=batch)
    return [r["reply"] for r in run(suite, m, cache=False).records]


def differ(x, y):
    return sum(a != b for a, b in zip(x, y, strict=True))


model, tok = assistant("base")
greedy = {n: replies(model, SUITE, n) for n in (64, 16, 1)}
print("greedy, batch 16 vs 64:", differ(greedy[16], greedy[64]), "replies differ;",
      "batch 1 vs 64:", differ(greedy[1], greedy[64]))
groups = defaultdict(list)  # the first step of each reply: prompts of one length together
for r in SUITE.requests():
    groups[len(tok.render(r, open_reply=True))].append(tok.render(r, open_reply=True))
with torch.no_grad():
    together = [model(torch.tensor(g))[:, -1] for g in groups.values()]
    alone = [torch.cat([model(torch.tensor([p]))[:, -1] for p in g]) for g in groups.values()]
gap = max((x - y).abs().max().item() for x, y in zip(together, alone, strict=True))
top2 = torch.cat(together).topk(2).values
print(f"  first-step logits, batched vs alone: max difference {gap:.1e};"
      f" smallest top-2 margin {(top2[:, 0] - top2[:, 1]).min():.3f}")
hot = SUITE.replace(decoding=Decoding(temperature=0.7))
print("t=0.7 seed 0, batch 1 vs 64:", differ(replies(model, hot, 1), replies(model, hot, 64)))
rounded = assistant("base")[0].to(torch.bfloat16).to(torch.float32)  # weights in bf16
other = replies(rounded, SUITE, 64)
print("greedy, weights rounded to bfloat16:", differ(other, greedy[64]), "replies differ")
for x, y, item in zip(greedy[64], other, SUITE.items, strict=True):
    if x != y:
        print(f"   {item.prompt!r:<34} {x!r:>10} -> {y!r}")
