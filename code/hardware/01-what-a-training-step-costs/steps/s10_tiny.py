import torch
import torch.nn.functional as F
from lab.base_model import SMALL, TINY
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.timing import measure, profile_table

data = load_corpus("sample").train


def make_step(cfg, B, T):
    """A model of shape cfg, its optimiser and one fixed batch: the step function."""
    torch.manual_seed(0)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = batch(data, T, B, torch.Generator().manual_seed(0))

    def step():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return step


for name, cfg, B, T in (("tiny", TINY, 8, 16), ("small", SMALL, 16, 64)):
    step = make_step(cfg, B, T)
    t = measure(step, repeat=30, warmup=5)
    median = t.median
    rows = profile_table(step, steps=10, warmup=0)
    calls = sum(r["calls"] for r in rows) // 10
    mm = sum(r["self_s"] for r in rows if r["name"] in ("aten::mm", "aten::addmm", "aten::bmm"))
    share = mm / sum(r["self_s"] for r in rows)
    print(f"{name:5s} B={B:2d} T={T:2d}: {median * 1e3:5.2f} ms a step, {calls} operator calls, "
          f"{median / calls * 1e6:4.1f} us a call, matrix products {share:.0%}")
    print(f"      first step {t.first * 1e3:.1f} ms, {t.first / median:.0f} times the median")
