import socket
import subprocess
import sys

import torch
from lab.ddp import agree, all_reduce_mean, connect, digest
from lab.denoisers import UNet
from lab.diffusion import diffusion_loss
from lab.runcache import atomic_save, cache_dir
from s01_ema import SCHEDULE, TRAIN_X, shrink

DATA, STEPS, BATCH = shrink(TRAIN_X[:2000], 8), 20, 64


def global_batch(g):
    """Images, noise levels and noise for the whole batch, drawn alike on every rank."""
    idx = torch.randint(len(DATA), (BATCH,), generator=g)
    k = torch.randint(1, SCHEDULE.T + 1, (BATCH,), generator=g)
    return DATA[idx], k, torch.randn(BATCH, 1, 8, 8, generator=g)


def network():
    torch.manual_seed(0)
    return UNet(1, base=8, attention=(False, False))


def run(rank=0, world=1, port=None):
    model, g = network(), torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    group = connect(rank, world, port) if world > 1 else None
    part = slice(rank * BATCH // world, (rank + 1) * BATCH // world)  # this rank's rows
    for _ in range(STEPS):
        x, k, noise = (t[part] for t in global_batch(g))
        loss = diffusion_loss(model, SCHEDULE, x, g, k=k, noise=noise, target="v")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if group:
            all_reduce_mean(group, model.parameters())  # mean of the halves
        opt.step()
    if group:
        agree(group, digest(model))  # fails unless both ranks hold the same bits
    return model


if __name__ == "__main__" and sys.argv[1:2] == ["--rank"]:
    model = run(int(sys.argv[2]), 2, int(sys.argv[3]))
    if sys.argv[2] == "0":
        atomic_save(model.state_dict(), cache_dir() / "gi25-ddp-rank0.pt")
elif __name__ == "__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    ranks = [subprocess.Popen([sys.executable, __file__, "--rank", r, port]) for r in "01"]
    assert all(p.wait() == 0 for p in ranks)
    two, one = network(), run()
    two.load_state_dict(torch.load(cache_dir() / "gi25-ddp-rank0.pt"))
    gap = max(float((a - b).abs().max()) for a, b in
              zip(two.state_dict().values(), one.state_dict().values(), strict=True))
    print(f"two processes, 32 images each: the ranks agree, digest {digest(two)}")
    print(f"one process, all 64 images   : digest {digest(one)}; largest gap {gap:.1e}")
