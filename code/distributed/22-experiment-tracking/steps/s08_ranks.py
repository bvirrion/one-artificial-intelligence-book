"""A new file: four ranks of data-parallel training on chapter 2's mesh, each logging to the same run. Without a rank
column the rows of a step repeat four times with four different losses; with one, the reader keeps rank 0's."""
import multiprocessing as mp
import tempfile
from collections import Counter

import torch
import torch.nn.functional as F
from lab import tracker
from lab.collectives import all_reduce, connect_mesh
from lab.ddp import global_batch
from tiny import DEFAULT, fresh, train_data

WORLD, PORT = 4, 29977


def rank_main(rank, root, run_id, with_rank, out):
    group = connect_mesh(rank, WORLD, PORT + with_rank, timeout=60)
    run = tracker.attach(root, run_id)
    model, opt, g = fresh(DEFAULT)
    for step in range(101):
        x, y = global_batch(train_data, g, WORLD, 8, 32, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        if step % 25 == 0:
            run.log(step, rank=rank if with_rank else None, loss=loss.item())
        grad = all_reduce(group, torch.cat([p.grad.reshape(-1) for p in model.parameters()])) / WORLD
        start = 0
        for p in model.parameters():
            p.grad.copy_(grad[start : start + p.numel()].reshape(p.shape))
            start += p.numel()
        opt.step()
    out.put(rank)


def launch(root, run_id, with_rank):
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    ranks = [ctx.Process(target=rank_main, args=(r, root, run_id, with_rank, out)) for r in range(WORLD)]
    for p in ranks:
        p.start()
    done = sorted(out.get(timeout=300) for _ in ranks)
    for p in ranks:
        p.join()
    return done


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        for with_rank in (False, True):
            run = tracker.start_run(root, f"ranks, rank column {with_rank}", DEFAULT)
            launch(root, run.id, with_rank)
            rows, _ = tracker.read_lines(run.dir / "metrics.jsonl")
            per_step = Counter(r["step"] for r in rows)
            distinct = {s: len({r["loss"] for r in rows if r["step"] == s}) for s in per_step}
            print(f"rank column {with_rank}: {len(rows)} rows; rows per step {sorted(set(per_step.values()))};",
                  f"distinct losses per step {sorted(set(distinct.values()))}")
            if with_rank:
                metrics, _ = tracker.read_metrics(root, run.id, rank=0)
                print("  read_metrics(rank=0):", {s: round(r["loss"], 3) for s, r in metrics.items()})
