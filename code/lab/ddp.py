"""Minimal data parallelism over sockets, as built in Book 8 ch. 2 and ch. 7: every worker talks to rank 0.

all_reduce_mean sums gradients in rank order at rank 0, so the result does not depend on the order of arrival.
Any closed connection, or a timeout if one is set, raises PeerLost.
"""
import hashlib
import socket
import struct
import time

import torch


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
