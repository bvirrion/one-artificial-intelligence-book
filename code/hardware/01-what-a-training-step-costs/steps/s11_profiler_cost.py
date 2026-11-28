import torch
import torch.nn.functional as F
from lab.base_model import SMALL, TINY
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.timing import measure, profile_table, quiet_stderr
from torch.profiler import ProfilerActivity, profile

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
    calls = sum(r["calls"] for r in profile_table(step, steps=1, warmup=1))  # a warm step
    plain = measure(step, repeat=30, warmup=5).median
    prof = profile(activities=[ProfilerActivity.CPU])
    with quiet_stderr():
        prof.__enter__()
    profiled = measure(step, repeat=30, warmup=5).median  # the same steps, recorded
    with quiet_stderr():
        prof.__exit__(None, None, None)
    extra = profiled - plain
    print(f"{name:5s}: {plain * 1e3:5.2f} ms plain, {profiled * 1e3:5.2f} ms profiled, "
          f"+{extra / plain:.0%}, {extra / calls * 1e6:.2f} us more a call")
