"""Ranks 0 and 1 compute the same shard, and so do ranks 2 and 3. Rank 0 already receives every gradient in the
all-reduce, so it compares each pair before it averages."""
import torch
from faulty import run
from lab import ddp


def checked_mean(group, parameters, step, log):
    """lab.ddp.all_reduce_mean, plus a comparison of the two copies of each shard."""
    parameters = list(parameters)
    flat = torch.cat([p.grad.reshape(-1) for p in parameters])
    if group.rank == 0:
        got = [flat] + [torch.frombuffer(bytearray(ddp._recv(group.peers[r])), dtype=flat.dtype) for r in (1, 2, 3)]
        log["mismatch"] = log.get("mismatch", []) + [(step, a, a + 1) for a in (0, 2) if not got[a].equal(got[a + 1])]
        total = flat.clone()
        for r in (1, 2, 3):
            total += got[r]
        mean = total / group.world
        for r in (1, 2, 3):
            ddp._send(group.peers[r], mean.numpy().tobytes())
    else:
        ddp._send(group.peers[0], flat.numpy().tobytes())
        mean = torch.frombuffer(bytearray(ddp._recv(group.peers[0])), dtype=flat.dtype)
    start = 0
    for p in parameters:
        p.grad.copy_(mean[start : start + p.numel()].reshape(p.shape))
        start += p.numel()


if __name__ == "__main__":
    logs, _ = run(29790, pairs=True, reduce=checked_mean, bad=(2, 0.005, 12))
    print("the fault fired at steps", logs[2]["fired"])
    print("pairs that disagreed (step, rank, rank):", logs[0]["mismatch"])
