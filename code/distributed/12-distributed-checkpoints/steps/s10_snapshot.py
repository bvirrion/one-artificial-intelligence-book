import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import time

import torch
import torch.nn.functional as F
from lab.collectives import all_gather, all_reduce, connect_mesh, reduce_scatter
from lab.data import load_sample
from lab.ddp import PeerLost, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split

PORT, WORLD, GLOBAL, BLOCK, STEPS, EVERY = 29720, 4, 12, 32, 400, 100
RATE, WAIT = 2e6, 20  # an injected disk of 2 MB/s; a save is committed 20 steps after it starts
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
    commit(root, shard, step, len(data), hashlib.sha256(data).digest())


def commit(root, shard, step, size, sha):
    """After every rank has written: rank 0 writes the manifest, then COMMIT."""
    group = shard.group
    checksum = torch.frombuffer(bytearray(sha), dtype=torch.uint8)
    sums, sizes = all_gather(group, checksum), all_gather(group, torch.tensor([size]))  # also a barrier
    if group.rank == 0:
        n = shard.piece.numel()
        shards = [{"file": f"shard-{r}.pt", "offset": r * n, "length": n, "bytes": sizes[r].item(),
                   "sha256": sums[32 * r : 32 * r + 32].numpy().tobytes().hex()} for r in range(group.world)]
        manifest = {"step": step, "world": group.world, "numel": shard.numel, "shards": shards}
        durable(os.path.join(folder(root, step), "manifest.json"), json.dumps(manifest, indent=1).encode())
        durable(os.path.join(folder(root, step), "COMMIT"), b"")  # written last: the checkpoint exists from here on


class SlowFile:
    """A file on a disk that takes 1 / RATE seconds per byte, injected; it counts and hashes what it writes."""

    def __init__(self, path):
        self.f, self.sha, self.size = open(path, "wb"), hashlib.sha256(), 0

    def write(self, data):
        data = bytes(data)  # torch may hand over a view of the live tensor: take its bytes as they are now
        time.sleep(len(data) / RATE)
        self.size += self.f.write(data)
        self.sha.update(data)
        return len(data)

    def flush(self):
        self.f.flush()
        os.fsync(self.f.fileno())


def write_behind(root, rank, state, result):
    """In a thread: stream the shard to the disk while training goes on; keep its size and checksum."""
    os.makedirs(folder(root, state["step"]), exist_ok=True)
    out = SlowFile(os.path.join(folder(root, state["step"]), f"shard-{rank}.pt"))
    torch.save(state, out)
    out.flush()
    out.f.close()
    result.update(size=out.size, sha=out.sha.digest())


def snapshot(state):
    """A copy, taken now, of every tensor in `state`."""
    return {key: value.clone() if torch.is_tensor(value) else value for key, value in state.items()}


def which_steps(path, seen):
    """For each saved tensor, the step whose values it holds, or None."""
    saved = torch.load(path)
    return {key: next((s for s, values in seen.items() if torch.equal(values[key], saved[key])), None)
            for key in ("weights", "exp_avg", "exp_avg_sq", "adam_step")}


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


def load_resharded(root, step, rank, world):
    """Rank `rank` of `world`'s slice of each sharded tensor, cut from the old shards it overlaps."""
    with open(os.path.join(folder(root, step), "manifest.json")) as f:
        manifest = json.load(f)
    n = -(-manifest["numel"] // world)  # the new slice length
    lo, hi = rank * n, (rank + 1) * n
    parts = {"weights": [], "exp_avg": [], "exp_avg_sq": []}
    for r, entry in enumerate(manifest["shards"]):
        a, b = max(lo, entry["offset"]), min(hi, entry["offset"] + entry["length"], manifest["numel"])
        if a < b:
            old = read(root, step, r)
            for key, cut in parts.items():
                cut.append(old[key][a - entry["offset"] : b - entry["offset"]])
    mine = {key: F.pad(torch.cat(cut), (0, n - sum(c.numel() for c in cut))) for key, cut in parts.items()}
    shared = read(root, step, 0)
    return mine | {key: shared[key] for key in ("adam_step", "step", "generator")}


def worker(rank, world, port, steps, root, queue, kill):
    try:
        group = connect_mesh(rank, world, port, timeout=20)
        shard = Sharded(group)
        g = torch.Generator().manual_seed(2)
        start = latest_complete(root) if root else None
        loaded, losses, writer, seen = None, [], None, {}
        if start is not None:
            state = load_resharded(root, start, rank, world)
            start = shard.load(state, state, g)
            loaded = digest(shard.model)
        for step in range(start or 0, steps):
            x, y = global_batch(train_data, g, world, GLOBAL // world, BLOCK, rank)
            losses.append(shard.step(x, y))
            if writer:
                seen[step + 1] = snapshot(shard.state(g, step + 1))
            if root and (step + 1) % EVERY == 0 and step + 1 + WAIT <= steps:
                saving, seen, result = step + 1, {step + 1: snapshot(shard.state(g, step + 1))}, {}
                state = snapshot(shard.state(g, step + 1))  # a copy in memory first: training may change the rest
                writer = threading.Thread(target=write_behind, args=(root, rank, state, result))
                writer.start()
            if writer and step + 1 == saving + WAIT:
                writer.join()
                writer = None
                commit(root, shard, saving, result["size"], result["sha"])
                if rank == 0:
                    found = which_steps(os.path.join(folder(root, saving), "shard-0.pt"), seen)
                    print(f"step {saving}, shard 0:", ", ".join(f"{key} from step {s}" for key, s in found.items()))
        queue.put((rank, digest(shard.model), loaded, losses[0]))
    except PeerLost:
        os._exit(3)  # a peer died: this rank stops too, as a launcher would stop it
    except ValueError as error:
        print(f"rank {rank} refuses to resume: {error}")
        os._exit(4)
    except RuntimeError as error:
        if rank == 0:  # every rank fails the same way
            print(f"rank {rank}: {error}")
        os._exit(5)


def run(world, port, steps, root=None, kill=None):
    """Train with `world` ranks up to `steps`; the fingerprints at the end and after loading, and the first loss."""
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
    return sorted(queue.get() for _ in procs)[0][1:]


unbroken = run(WORLD, PORT, STEPS)[0]
with tempfile.TemporaryDirectory() as root:
    run(WORLD, PORT, 300 + WAIT, root)
    resumed = run(WORLD, PORT, STEPS, root)[0]
print("resumed from step 300, the weights at step 400 are", "the unbroken run's" if resumed == unbroken else "new")

numel = sum(p.numel() for p in TinyGPT(tok.vocab_size, d=32, block_size=BLOCK).parameters())
print(f"{'ranks':>5} {'shard bytes':>11} {'synchronous':>11} {'snapshot':>8}   training stops for, ms")
for world in (1, 2, 4, 8, 16):
    n = -(-numel // world)
    state = {"weights": torch.randn(n), "exp_avg": torch.randn(n), "exp_avg_sq": torch.randn(n),
             "adam_step": torch.tensor(300.0), "step": 300, "generator": torch.Generator().get_state()}
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        write_behind(tmp, 0, state, result := {})  # called in the training thread: the save it waits for
        synchronous = time.perf_counter() - start
    start = time.perf_counter()
    snapshot(state)
    copy = time.perf_counter() - start
    print(f"{world:5} {result['size']:11,} {synchronous * 1e3:11.1f} {copy * 1e3:8.3f}")
