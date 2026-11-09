import hashlib
import multiprocessing as mp
import os
import socket
import struct
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.model import TinyGPT
from lab.trainer import split


class PeerLost(Exception):
    pass


class Group:
    def __init__(self, rank, world, peers):
        self.rank, self.world, self.peers = rank, world, peers


def connect(rank, world, port, timeout=None):
    """Join a group of `world` processes on this machine. timeout=None waits forever on a silent peer."""
    if rank == 0:
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", port))
        server.listen(world)
        peers = {}
        for _ in range(world - 1):
            conn, _addr = server.accept()
            peers[struct.unpack("!i", _read(conn, 4))[0]] = conn
        server.close()
    else:
        for _ in range(500):
            try:
                conn = socket.create_connection(("127.0.0.1", port))
                break
            except ConnectionRefusedError:
                time.sleep(0.01)
        else:
            raise PeerLost("rank 0 never came up")
        conn.sendall(struct.pack("!i", rank))
        peers = {0: conn}
    for conn in peers.values():
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(timeout)
    return Group(rank, world, peers)


def _read(conn, n):
    chunks = []
    while n:
        try:
            chunk = conn.recv(n)
        except (TimeoutError, OSError) as e:
            raise PeerLost(str(e)) from e
        if not chunk:
            raise PeerLost("connection closed")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _send(conn, payload):
    try:
        conn.sendall(struct.pack("!q", len(payload)) + payload)
    except OSError as e:
        raise PeerLost(str(e)) from e


def _recv(conn):
    return _read(conn, struct.unpack("!q", _read(conn, 8))[0])


def all_reduce_mean(group, parameters):
    """Replace each parameter's gradient by its mean over the group."""
    parameters = list(parameters)
    flat = torch.cat([p.grad.reshape(-1) for p in parameters])
    if group.rank == 0:
        total = flat.clone()
        for r in sorted(group.peers):
            total += torch.frombuffer(bytearray(_recv(group.peers[r])), dtype=flat.dtype)
        mean = total / group.world
        for r in sorted(group.peers):
            _send(group.peers[r], mean.numpy().tobytes())
    else:
        _send(group.peers[0], flat.numpy().tobytes())
        mean = torch.frombuffer(bytearray(_recv(group.peers[0])), dtype=flat.dtype)
    start = 0
    for p in parameters:
        p.grad.copy_(mean[start : start + p.numel()].reshape(p.shape))
        start += p.numel()


def global_batch(data, generator, world, per_rank, block_size, rank):
    """Every rank draws the same global batch from the same generator, then keeps its own slice."""
    starts = torch.randint(len(data) - block_size - 1, (world * per_rank,), generator=generator)
    mine = starts[rank * per_rank : (rank + 1) * per_rank].tolist()
    x = torch.stack([data[s : s + block_size] for s in mine])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in mine])
    return x, y


def digest(model):
    """A short fingerprint of the exact bits of every weight."""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()[:12]


def agree(group, text):
    """Fail unless every rank holds the same string."""
    if group.rank == 0:
        for r in sorted(group.peers):
            other = _recv(group.peers[r]).decode()
            assert other == text, f"rank {r} holds {other}, rank 0 holds {text}"
        for r in sorted(group.peers):
            _send(group.peers[r], b"ok")
    else:
        _send(group.peers[0], text.encode())
        _recv(group.peers[0])


PORT, PER_RANK, BLOCK, WIDTH, STEPS, CHECK = 29650, 8, 32, 32, 600, 25
TOLERANCE, TIMEOUT = 1e-5, 10
RECORD = (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 600)
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def flat_weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def train(step_fn, world, rank):
    """One run of the loop; step_fn(model, step) runs between backward and the update. Returns the kept weights."""
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    kept = {}
    for step in range(1, STEPS + 1):
        x, y = global_batch(train_data, g, world, 4 * PER_RANK // world, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        step_fn(model, step)
        opt.step()
        if step == 1:
            kept["windows"] = sorted(map(tuple, x.tolist()))  # what this rank trained on first
        if step in RECORD:
            kept[step] = flat_weights(model).numpy()
    return kept


def worker(rank, world, port, queue):
    group = connect(rank, world, port, timeout=60)

    def reduce_and_check(model, step):
        all_reduce_mean(group, model.parameters())
        if step % CHECK == 0:
            agree(group, digest(model))

    try:
        queue.put((rank, train(reduce_and_check, world, rank)))
    except (AssertionError, PeerLost) as error:
        queue.put((rank, {"error": repr(error)}))


def dying_worker(rank, world, port, queue):
    group = connect(rank, world, port, timeout=TIMEOUT)
    if rank == world - 1:  # the last rank dies before its first gradient
        queue.put((rank, "died"))
        queue.close()
        queue.join_thread()
        os._exit(0)
    start = time.perf_counter()
    try:
        train(lambda model, step: all_reduce_mean(group, model.parameters()), world, rank)
        queue.put((rank, "trained on"))
    except PeerLost:
        queue.put((rank, f"PeerLost after {time.perf_counter() - start:.0f} s"))


def run(world, port, target=worker):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = sorted(queue.get(timeout=300) for _ in procs)
    for p in procs:
        p.join()
    return results


def check(name, passed):
    print(f"{'PASS' if passed else 'FAIL'}  {name}")
    return passed


one = train(lambda model, step: None, 1, 0)
first, second = run(4, PORT), run(4, PORT)
weights = [kept for _, kept in first]
if any("error" in kept for kept in weights + [kept for _, kept in second]):
    print("a run stopped:", [kept["error"] for kept in weights if "error" in kept])
else:
    check(f"against one process: every weight within {TOLERANCE:.0e} at every recorded step",
          all(abs(weights[0][s] - one[s]).max() < TOLERANCE for s in RECORD))
    check("twice: the same bytes at every recorded step", all((weights[0][s] == second[0][1][s]).all() for s in RECORD))
    check("every rank: the same bytes as rank 0", all((kept[STEPS] == weights[0][STEPS]).all() for kept in weights))
    check("one step: the four ranks' windows are the one process's 32",
          sorted(w for kept in weights for w in kept["windows"]) == one["windows"])
lost = [outcome for _, outcome in run(4, PORT, target=dying_worker)]
check("a lost peer: every other rank raises PeerLost", all(o.startswith("PeerLost") for o in lost[:3]))
