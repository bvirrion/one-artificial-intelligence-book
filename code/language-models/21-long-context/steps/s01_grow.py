import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from longctx import build  # noqa: E402


def step_cost(T, batch=4, repeats=5):
    """Laptop ms of one training step, and the bytes saved for the backward pass:
    the B x h x T x T attention tensors, and everything else."""
    torch.manual_seed(0)
    model = build("full", T)
    opt = torch.optim.AdamW(model.parameters())
    x = torch.randint(528, (batch, T + 1))
    saved, seen = {"attention": 0, "other": 0}, set()

    def keep(t):
        where = t.untyped_storage().data_ptr()
        if where not in seen:  # a view of a tensor already kept costs nothing more
            seen.add(where)
            part = "attention" if t.numel() == batch * 4 * T * T else "other"
            saved[part] += t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
        model(x[:, :-1]).logsumexp(-1).mean().backward()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - start)
    return 1000 * min(times), saved  # the fastest: the least disturbed by other jobs


print("    T   laptop ms a step   attention MB   other MB")
for T in (128, 256, 512, 1024, 2048):
    ms, saved = step_cost(T)
    att, other = saved["attention"] / 1e6, saved["other"] / 1e6
    print(f"{T:5d}   {ms:16.1f}   {att:12.1f}   {other:8.1f}")
