import faulthandler
import hashlib
import multiprocessing as mp
import re
import socket
import struct
import tempfile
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


PORT, PER_RANK, BLOCK, WIDTH, STEPS, CHECK, WAIT = 29646, 8, 32, 32, 300, 25, 3
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def flat_weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def worker(rank, world, port, queue):
    group = connect(rank, world, port, timeout=60)
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    g = torch.Generator().manual_seed(2)
    for step in range(1, STEPS + 1):
        x, y = global_batch(train_data, g, world, PER_RANK, BLOCK, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
        if rank == 0 or not BROKEN:  # BROKEN: chapter 6's schedule, stepped on rank 0 only
            sched.step()
        if step % CHECK == 0:
            try:
                agree(group, digest(model))
            except (AssertionError, PeerLost) as error:
                queue.put((rank, f"step {step}: {type(error).__name__}"))
                return
    queue.put((rank, f"ran to the end, weights {digest(model)}"))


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


def dead_on_arrival(rank, world, port, queue):
    if rank == 2:
        return  # gone before connect: it never reaches rank 0's accept
    if rank == 0:
        faulthandler.dump_traceback_later(WAIT, exit=True, file=trace)  # after WAIT s: print where, and end
    try:
        worker(rank, world, port, queue)
    except PeerLost as error:  # a peer that dies shows as an end of file or as a reset, whichever comes first
        said = "connection closed" if isinstance(error.__cause__, ConnectionResetError) else error
        queue.put((rank, f"PeerLost: {said}"))


BROKEN = False
trace = tempfile.TemporaryFile()
ctx = mp.get_context("fork")
queue = ctx.Queue()
procs = [ctx.Process(target=dead_on_arrival, args=(r, 3, PORT, queue)) for r in range(3)]
for p in procs:
    p.start()
procs[0].join()
trace.seek(0)
frames = re.findall(r"line \d+ in (\w+)", trace.read().decode())
print(f"rank 0 after {WAIT} s: in {' <- '.join(f for f in frames if f in ('accept', 'connect', 'worker'))}")
print(f"rank 1: {queue.get(timeout=60)[1]}")
for p in procs:
    p.join()
