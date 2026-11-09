"""Collectives between processes on one machine, over sockets, as built in Book 8 ch. 2.

connect_mesh gives every pair of ranks its own socket. Every collective returns a new tensor and leaves its input alone;
every rank passes a tensor of the right shape, and only the root's values matter for a broadcast. The group counts what
this rank sent and received, and in how many rounds. throttle() injects a limit on the bytes each rank sends and
receives per second, so that a laptop's loopback behaves like a link of that speed in each direction: anything measured
under it is injected, and says so.
"""
import socket
import struct
import threading
import time

import torch

from lab.ddp import Group, PeerLost


class Mesh(Group):
    """A lab.ddp.Group in which every rank has a socket to every other rank, with counters."""

    def __init__(self, rank, world, peers):
        super().__init__(rank, world, peers)
        self.limit = None
        self._free = {"out": 0.0, "in": 0.0}
        self.reset()

    def reset(self):
        self.messages = self.sent = self.received = self.rounds = 0


def connect_mesh(rank, world, port, timeout=None):
    """Rank r listens on port + r, connects to every lower rank, then accepts every higher one."""
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port + rank))
    server.listen(world)
    server.settimeout(timeout)
    peers = {}
    for other in range(rank):
        for _ in range(500):
            try:
                conn = socket.create_connection(("127.0.0.1", port + other))
                break
            except ConnectionRefusedError:
                time.sleep(0.01)
        else:
            raise PeerLost(f"rank {other} never came up")
        conn.sendall(struct.pack("!i", rank))
        peers[other] = conn
    for _ in range(rank + 1, world):
        try:
            conn, _addr = server.accept()
        except TimeoutError as e:
            raise PeerLost("a higher rank never connected") from e
        peers[struct.unpack("!i", _read(conn, 4))[0]] = conn
    server.close()
    for conn in peers.values():
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(timeout)
    return Mesh(rank, world, peers)


def throttle(group, bytes_per_s):
    """Inject a limit on this rank's sending and on its receiving, each in bytes per second; None removes it."""
    group.limit = bytes_per_s


def _pace(group, side, nbytes, start):
    """Sleep until `nbytes` could have passed this rank's link since `start`, after the bytes already queued on it."""
    if group.limit is None:
        return
    done = max(start, group._free[side]) + nbytes / group.limit
    group._free[side] = done
    time.sleep(max(0.0, done - time.perf_counter()))


def _read(conn, n):
    chunks = []
    while n:
        try:
            chunk = conn.recv(min(n, 1 << 20))
        except OSError as e:
            raise PeerLost(str(e)) from e
        if not chunk:
            raise PeerLost("connection closed")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def send(group, peer, tensor):
    payload = tensor.contiguous().numpy().tobytes()
    _pace(group, "out", len(payload), time.perf_counter())
    try:
        group.peers[peer].sendall(struct.pack("!q", len(payload)) + payload)
    except OSError as e:
        raise PeerLost(str(e)) from e
    group.messages += 1
    group.sent += len(payload)


def recv(group, peer, like):
    """A tensor with the dtype and shape of `like`, from `peer`."""
    conn, start = group.peers[peer], time.perf_counter()
    payload = _read(conn, struct.unpack("!q", _read(conn, 8))[0])
    _pace(group, "in", len(payload), start)  # a receive that waited for a paced sender has already paid
    group.received += len(payload)
    return torch.frombuffer(bytearray(payload), dtype=like.dtype).reshape(like.shape)


def exchange(group, to, tensor, frm, like):
    """Send to one peer while receiving from another, so that two large messages cannot block each other."""
    failed = []

    def sender():
        try:
            send(group, to, tensor)
        except PeerLost as e:
            failed.append(e)

    thread = threading.Thread(target=sender)
    thread.start()
    got = recv(group, frm, like)
    thread.join()
    if failed:
        raise failed[0]
    return got


def broadcast(group, t, root=0, algo="tree"):
    rank, world = group.rank, group.world
    if algo == "star":
        if rank == root:
            for r in range(world):
                if r != root:
                    send(group, r, t)
                    group.rounds += 1
            return t.clone()
        group.rounds += 1
        return recv(group, root, t)
    v = (rank - root) % world  # binomial tree on ranks relative to the root
    out = t.clone() if v == 0 else None
    mask = 1
    while mask < world:
        if v < mask and v + mask < world:
            send(group, (v + mask + root) % world, out)
        elif mask <= v < 2 * mask:
            out = recv(group, (v - mask + root) % world, t)
        group.rounds += 1
        mask *= 2
    return out


def _ring_all_gather(group, chunks):
    """chunks[rank] is filled; the others give only their shapes. Returns every rank's chunk, in rank order."""
    rank, world = group.rank, group.world
    right, left = (rank + 1) % world, (rank - 1) % world
    chunks = list(chunks)
    for step in range(world - 1):
        out, into = (rank - step) % world, (rank - step - 1) % world
        chunks[into] = exchange(group, right, chunks[out], left, chunks[into])
        group.rounds += 1
    return chunks


def all_gather(group, t):
    """Every rank's tensor, concatenated along the first dimension in rank order, on every rank."""
    chunks = [t if r == group.rank else torch.empty_like(t) for r in range(group.world)]
    return torch.cat(_ring_all_gather(group, chunks))


def _ring_reduce_scatter(group, chunks):
    rank, world = group.rank, group.world
    right, left = (rank + 1) % world, (rank - 1) % world
    chunks = [c.clone() for c in chunks]
    for step in range(world - 1):
        out, into = (rank - step - 1) % world, (rank - step - 2) % world
        chunks[into] = chunks[into] + exchange(group, right, chunks[out], left, chunks[into])
        group.rounds += 1
    return chunks


def reduce_scatter(group, t):
    """The sum over ranks of chunk `rank` of the flattened tensor, split as torch.tensor_split splits it."""
    chunks = list(torch.tensor_split(t.reshape(-1), group.world))
    return _ring_reduce_scatter(group, chunks)[group.rank]


def _doubling(group, t, size):
    """Recursive doubling among ranks 0 to size - 1, size a power of two."""
    rank = group.rank
    out, mask = t.clone(), 1
    while mask < size:
        partner = rank ^ mask
        theirs = exchange(group, partner, out, partner, out)
        out = out + theirs if rank < partner else theirs + out
        group.rounds += 1
        mask *= 2
    return out


def all_reduce(group, t, op="mean", algo="ring"):
    rank, world = group.rank, group.world
    if algo == "star":  # the shape of lab.ddp.all_reduce_mean: sum at rank 0 in rank order, then send back
        if rank == 0:
            total = t.clone()
            for r in range(1, world):
                total = total + recv(group, r, t)
                group.rounds += 1
            for r in range(1, world):
                send(group, r, total)
                group.rounds += 1
        else:
            send(group, 0, t)
            total = recv(group, 0, t)
            group.rounds += 2
    elif algo == "doubling":
        low = 1 << (world.bit_length() - 1)  # the largest power of two not above world
        if rank >= low:  # fold: an extra rank hands its tensor to a partner below, and gets the result back
            send(group, rank - low, t)
            total = recv(group, rank - low, t)
            group.rounds += 2
        else:
            extra = rank + low < world
            folded = t + recv(group, rank + low, t) if extra else t.clone()
            total = _doubling(group, folded, low)
            if extra:
                send(group, rank + low, total)
            group.rounds += 2 * extra
    elif algo == "ring":
        chunks = list(torch.tensor_split(t.reshape(-1), world))
        total = torch.cat(_ring_all_gather(group, _ring_reduce_scatter(group, chunks))).reshape(t.shape)
    else:
        raise ValueError(f"unknown algorithm {algo}")
    return total / world if op == "mean" else total


def barrier(group):
    """Return once every rank has called it."""
    all_reduce(group, torch.zeros(1), op="sum", algo="star")
