import io
import multiprocessing as mp
import os
import sys
import tempfile

import torch
import torch.nn.functional as F
from lab.collectives import all_gather, all_reduce, connect_mesh, reduce_scatter
from lab.data import load_sample
from lab.ddp import PeerLost, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split

PORT, WORLD, GLOBAL, BLOCK, STEPS, EVERY = 29720, 4, 12, 32, 400, 100
sys.stdout.reconfigure(line_buffering=True)
tok, tokens = load_sample()
train_data, _ = split(tokens)


class Sharded:
    """Rank r owns slice r of the flat parameter vector: those weights and their Adam state, and nothing else."""

    def __init__(self, group):
        self.group = group
        torch.manual_seed(1)
        self.model = TinyGPT(tok.vocab_size, d=32, block_size=BLOCK)
        flat = torch.nn.utils.parameters_to_vector(self.model.parameters()).detach()
        self.numel = flat.numel()
        self.piece = torch.nn.Parameter(self.padded(flat).chunk(group.world)[group.rank].clone())
        self.opt = torch.optim.AdamW([self.piece], lr=3e-3)

    def padded(self, flat):
        return F.pad(flat, (0, -self.numel % self.group.world))

    def gather(self):
        """Every rank rebuilds the full weights from the slices, to compute with."""
        flat = all_gather(self.group, self.piece.detach())
        torch.nn.utils.vector_to_parameters(flat[: self.numel], self.model.parameters())

    def step(self, x, y):
        loss = F.cross_entropy(self.model(x).flatten(0, 1), y.flatten())
        self.model.zero_grad()
        loss.backward()
        grad = torch.cat([p.grad.reshape(-1) for p in self.model.parameters()])
        self.piece.grad = reduce_scatter(self.group, self.padded(grad)) / self.group.world
        self.opt.step()
        self.gather()
        return all_reduce(self.group, loss.detach().reshape(1), algo="star").item()

    def state(self, g, step):
        """What this rank must save: its slice, its Adam state, and the step and generator every rank shares."""
        adam = self.opt.state[self.piece]
        return {"weights": self.piece.detach(), "exp_avg": adam["exp_avg"], "exp_avg_sq": adam["exp_avg_sq"],
                "adam_step": adam["step"], "step": step, "generator": g.get_state()}

    def load(self, mine, shared, g):
        """Restore this rank's slice from `mine`; the step and generator, the same on every rank, from `shared`."""
        with torch.no_grad():
            self.piece.copy_(mine["weights"])
        self.opt.state[self.piece] = {"step": mine["adam_step"], "exp_avg": mine["exp_avg"],
                                      "exp_avg_sq": mine["exp_avg_sq"]}
        g.set_state(shared["generator"])
        self.gather()
        return shared["step"]


def save(root, rank, state, die_midway=False):
    """Write shard-<rank>.pt by a temporary file and a rename, so that the file is either old or new, never torn."""
    buffer = io.BytesIO()
    torch.save(state, buffer)
    data, path = buffer.getvalue(), os.path.join(root, f"shard-{rank}.pt")
    with open(path + ".tmp", "wb") as f:
        f.write(data[: len(data) // 2])
        if die_midway:
            os._exit(9)  # the node dies with half the shard written
        f.write(data[len(data) // 2 :])
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def read(root, rank):
    return torch.load(os.path.join(root, f"shard-{rank}.pt"))


def worker(rank, world, port, steps, root, queue, kill):
    try:
        group = connect_mesh(rank, world, port, timeout=20)
        shard = Sharded(group)
        g = torch.Generator().manual_seed(2)
        start = 0
        if root and os.path.exists(os.path.join(root, "shard-0.pt")):
            start = shard.load(read(root, rank), read(root, 0), g)
            if rank == 0:
                print(f"resumed at step {start}")
        for step in range(start, steps):
            x, y = global_batch(train_data, g, world, GLOBAL // world, BLOCK, rank)
            loss = shard.step(x, y)
            if rank == 0 and step + 1 == steps:
                print(f"step {step + 1}: loss {loss:.3f}")
            if root and (step + 1) % EVERY == 0:
                save(root, rank, shard.state(g, step + 1), die_midway=kill == (rank, step + 1))
        queue.put((rank, digest(shard.model)))
    except PeerLost:
        os._exit(3)  # a peer died: this rank stops too, as a launcher would stop it


def run(world, port, steps, root=None, kill=None):
    """Train with `world` ranks up to `steps`; the weights' fingerprint, or None if a rank died."""
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, world, port, steps, root, queue, kill)) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        print("a rank died:", {r: p.exitcode for r, p in enumerate(procs) if p.exitcode})
        return None
    return sorted(queue.get() for _ in procs)[0][1]


numel = sum(p.numel() for p in TinyGPT(tok.vocab_size, d=32, block_size=BLOCK).parameters())
print(f"{WORLD} ranks, each owning {-(-numel // WORLD):,} of the {numel:,} weights and their Adam state")
unbroken = run(WORLD, PORT, STEPS)
print("unbroken run:", unbroken)
with tempfile.TemporaryDirectory() as root:
    run(WORLD, PORT, 300, root)  # a clean stop after the save at step 300
    resumed = run(WORLD, PORT, STEPS, root)
print("stopped and resumed:", resumed, "same" if resumed == unbroken else "DIFFERENT")
