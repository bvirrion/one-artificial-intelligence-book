import hashlib
import multiprocessing as mp
import selectors
import socket
import struct
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.model import TinyGPT
from lab.trainer import evaluate, split, windows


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
        waiting = selectors.DefaultSelector()
        for conn in group.peers.values():
            waiting.register(conn, selectors.EVENT_READ)
        for _ in group.peers:
            key = waiting.select()[0][0]  # whichever peer's gradient arrives first is added first
            total += torch.frombuffer(bytearray(_recv(key.fileobj)), dtype=flat.dtype)
            waiting.unregister(key.fileobj)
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


PORT, PER_RANK, BLOCK, WIDTH, STEPS = 29643, 8, 32, 32, 300
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def flat_weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def worker(rank, world, port, queue):
    group = connect(rank, world, port, timeout=60)
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(100 + rank)  # each rank draws its own windows
    for _ in range(STEPS):
        x, y = windows(train_data, torch.randint(len(train_data) - BLOCK - 1, (PER_RANK,), generator=g), BLOCK)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
    queue.put((rank, flat_weights(model).numpy(), evaluate(model, val_data, BLOCK)[0]))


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


runs = [run(4, PORT)[0] for _ in range(3)]  # rank 0's weights and loss, three times
for attempt, (_, weights, val) in enumerate(runs, 1):
    gap = abs(torch.from_numpy(weights) - torch.from_numpy(runs[0][1])).max().item()
    print(f"run {attempt}: validation loss {val:.3f}, largest difference from run 1 {gap:.1e}")
hashes = {hashlib.sha256(weights.tobytes()).hexdigest() for _, weights, _ in runs}
print(f"bytes of the weights: {len(hashes)} distinct in {len(runs)} runs")
