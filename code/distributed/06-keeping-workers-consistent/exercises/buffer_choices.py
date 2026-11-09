"""Exercise: four ways to settle batch norm's running statistics after the run of s10_buffers.py, at four ranks."""
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

source = (Path(__file__).resolve().parents[1] / "steps" / "s10_buffers.py").read_text(encoding="utf8")
space = {"__name__": "s10"}
exec(compile(source[: source.index("for rank, weights, buffers, val in run(4, PORT):")], "s10", "exec"), space)
all_reduce_mean, connect = space["all_reduce_mean"], space["connect"]
D, PER_RANK, STEPS, teacher = space["D"], space["PER_RANK"], space["STEPS"], space["teacher"]


def settle(model, group, how):
    stats = [b for b in model.buffers() if b.is_floating_point()]
    if how == "rank 0's":  # the mean of rank 0's values times the world and zeros elsewhere is rank 0's values
        for b in stats:
            b.mul_(group.world if group.rank == 0 else 0)
    if how in ("rank 0's", "averaged"):
        all_reduce_mean(group, [SimpleNamespace(grad=b, shape=b.shape, numel=b.numel) for b in stats])
    if how == "recomputed":  # the exact statistics of 64 fresh batches of the training distribution
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.reset_running_stats()
                m.momentum = None  # a plain average over the batches below
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for _ in range(64):
                model(torch.randn(256, D, generator=g))


def worker(rank, world, port, queue):
    group = connect(rank, world, port, timeout=60)
    model = space["make_model"]()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    g = torch.Generator().manual_seed(2)
    for _ in range(STEPS):
        x = torch.randn(world * PER_RANK, D, generator=g)[rank * PER_RANK : (rank + 1) * PER_RANK]
        loss = F.mse_loss(model(x), torch.sin(x @ teacher / 4))
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    results = []
    for how in ("own", "rank 0's", "averaged", "recomputed"):
        model.load_state_dict(saved)
        model.train()
        settle(model, group, how)
        model.eval()
        with torch.no_grad():
            results.append(F.mse_loss(model(space["x_val"]), space["y_val"]).item())
    queue.put((rank, results))


losses = dict(space["run"](4, space["PORT"] + 2, target=worker))
for i, how in enumerate(("own", "rank 0's", "averaged", "recomputed")):
    values = [losses[r][i] for r in range(4)]
    print(f"{how:10s} statistics: validation loss {min(values):.6f} to {max(values):.6f} over the four ranks")
