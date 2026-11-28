import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.timing import profile_table

torch.manual_seed(0)
model = GPT(SMALL)  # untrained: a step's time does not depend on the values of the weights
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
data = load_corpus("sample").train
x, y = batch(data, 64, 16, torch.Generator().manual_seed(0))  # T=64, B=16


def step():
    """One training step as Book 5 trains SMALL: loss, gradients, clip, AdamW."""
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss


STEPS = 10
rows = profile_table(step, steps=STEPS, warmup=5)  # 10 steps, the largest self time first
total = sum(r["self_s"] for r in rows)
print(f"{len(rows)} operators, {sum(r['calls'] for r in rows) // STEPS} calls a step")
NAMED = ["aten::mm", "aten::addmm", "aten::bmm", "aten::_log_softmax", "aten::_log_softmax_backward_data",
         "aten::copy_", "aten::gelu", "aten::gelu_backward", "aten::masked_fill_", "Optimizer.step#AdamW.step"]
rank = {r["name"]: i + 1 for i, r in enumerate(rows)}  # 1 = the largest self time
by_name = {r["name"]: r for r in rows}
print(f"{'operator':34s} {'rank':>4s} {'calls':>5s} {'self ms':>8s} {'share':>6s}   (a step)")
for name in NAMED:
    r = by_name[name]
    ms, share = r["self_s"] / STEPS * 1e3, r["self_s"] / total
    print(f"{name:34s} {rank[name]:4d} {r['calls'] // STEPS:5d} {ms:8.2f} {share:6.1%}")
print(f"{'all operators':34s} {'':4s} {'':5s} {total / STEPS * 1e3:8.2f}")
