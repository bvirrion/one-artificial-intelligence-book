import hashlib
import io
import json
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


def durable(path, data):
    """Write the bytes and flush them to the disk, then flush the directory that names the file."""
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(os.path.dirname(path), os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)


def folder(root, step):
    return os.path.join(root, f"step-{step:06d}")


def save(root, shard, state, die_midway=False):
    """Each rank writes its shard in the step's directory; after a barrier, rank 0 writes the manifest, then COMMIT."""
    group, step = shard.group, state["step"]
    os.makedirs(folder(root, step), exist_ok=True)
    buffer = io.BytesIO()
    torch.save(state, buffer)
    data, path = buffer.getvalue(), os.path.join(folder(root, step), f"shard-{group.rank}.pt")
    if die_midway:
        with open(path, "wb") as f:
            f.write(data[: len(data) // 2])
        os._exit(9)  # the node dies with half the shard written
    durable(path, data)
    checksum = torch.frombuffer(bytearray(hashlib.sha256(data).digest()), dtype=torch.uint8)
    sums, sizes = all_gather(group, checksum), all_gather(group, torch.tensor([len(data)]))  # also a barrier
    if group.rank == 0:
        n = shard.piece.numel()
        shards = [{"file": f"shard-{r}.pt", "offset": r * n, "length": n, "bytes": sizes[r].item(),
                   "sha256": sums[32 * r : 32 * r + 32].numpy().tobytes().hex()} for r in range(group.world)]
        manifest = {"step": step, "world": group.world, "numel": shard.numel, "shards": shards}
        durable(os.path.join(folder(root, step), "manifest.json"), json.dumps(manifest, indent=1).encode())
        durable(os.path.join(folder(root, step), "COMMIT"), b"")  # written last: the checkpoint exists from here on


def latest_complete(root):
    """The newest step whose directory holds a COMMIT, or None."""
    done = [int(d[5:]) for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "COMMIT"))]
    return max(done, default=None)


def read(root, step, rank):
    """Rank `rank`'s shard of `step`, refused unless its bytes are those the manifest recorded."""
    with open(os.path.join(folder(root, step), "manifest.json")) as f:
        entry = json.load(f)["shards"][rank]
    with open(os.path.join(folder(root, step), entry["file"]), "rb") as f:
        data = f.read()
    if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"step {step}, {entry['file']}: the bytes are not those the manifest recorded")
    return torch.load(io.BytesIO(data))


def worker(rank, world, port, steps, root, queue, kill):
    try:
        group = connect_mesh(rank, world, port, timeout=20)
        shard = Sharded(group)
        g = torch.Generator().manual_seed(2)
        start = latest_complete(root) if root else None
        if start is not None:
            start = shard.load(read(root, start, rank), read(root, start, 0), g)
            if rank == 0:
                print(f"resumed at step {start}")
        for step in range(start or 0, steps):
            x, y = global_batch(train_data, g, world, GLOBAL // world, BLOCK, rank)
            loss = shard.step(x, y)
            if rank == 0 and step + 1 == steps:
                print(f"step {step + 1}: loss {loss:.3f}")
            if root and (step + 1) % EVERY == 0:
                save(root, shard, shard.state(g, step + 1), die_midway=kill == (rank, step + 1))
        queue.put((rank, digest(shard.model)))
    except PeerLost:
        os._exit(3)  # a peer died: this rank stops too, as a launcher would stop it
    except ValueError as error:
        print(f"rank {rank} refuses to resume: {error}")
        os._exit(4)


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


with tempfile.TemporaryDirectory() as root:
    run(WORLD, PORT, 300, root)
    path = os.path.join(folder(root, 300), "shard-2.pt")
    with open(path, "r+b") as f:
        f.seek(os.path.getsize(path) // 2)
        byte = f.read(1)[0]
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([byte ^ 1]))  # one bit flipped, as a bad disk or a bad copy would
    print("one bit flipped in the middle of", os.path.relpath(path, root))
    run(WORLD, PORT, STEPS, root)
