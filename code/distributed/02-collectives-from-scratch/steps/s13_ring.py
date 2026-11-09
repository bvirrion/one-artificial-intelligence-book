import multiprocessing as mp
import socket
import struct
import threading
import time

import torch

PORT, WORLD, N = 29530, 4, 250_000  # N floats: 1 MB per rank


class Group:
    def __init__(self, rank, world, peers):
        self.rank, self.world, self.peers = rank, world, peers
        self.messages = self.sent = self.received = self.rounds = 0


def read_exactly(conn, n):
    chunks = []
    while n:
        chunk = conn.recv(min(n, 1 << 20))
        if not chunk:
            raise ConnectionError("the other side closed the connection")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def send(group, peer, tensor):
    payload = tensor.contiguous().numpy().tobytes()
    group.peers[peer].sendall(struct.pack("!q", len(payload)) + payload)
    group.messages += 1
    group.sent += len(payload)


def recv(group, peer, like):
    conn = group.peers[peer]
    payload = read_exactly(conn, struct.unpack("!q", read_exactly(conn, 8))[0])
    group.received += len(payload)
    return torch.frombuffer(bytearray(payload), dtype=like.dtype).reshape(like.shape)


def exchange(group, to, tensor, frm, like):
    """Send to one peer in the background while receiving from another."""
    failed = []

    def sender():
        try:
            send(group, to, tensor)
        except Exception as e:  # raised again below, in the calling thread
            failed.append(e)

    thread = threading.Thread(target=sender, daemon=True)
    thread.start()
    got = recv(group, frm, like)
    thread.join()
    if failed:
        raise failed[0]
    return got


def connect_mesh(rank, world, port, timeout=10):
    """Rank r listens on port + r, calls every lower rank, then accepts every higher one."""
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port + rank))
    server.listen(world)
    server.settimeout(timeout)
    peers = {}
    for other in range(rank):
        for _ in range(500):
            try:
                peers[other] = socket.create_connection(("127.0.0.1", port + other))
                break
            except ConnectionRefusedError:
                time.sleep(0.01)
        peers[other].sendall(struct.pack("!i", rank))
    for _ in range(rank + 1, world):
        conn, _ = server.accept()
        peers[struct.unpack("!i", read_exactly(conn, 4))[0]] = conn
    server.close()
    for conn in peers.values():
        conn.settimeout(timeout)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return Group(rank, world, peers)


def broadcast_star(group, t, root=0):
    if group.rank == root:
        for r in range(group.world):
            if r != root:
                send(group, r, t)
                group.rounds += 1
        return t.clone()
    group.rounds += 1
    return recv(group, root, t)


def broadcast_tree(group, t, root=0):
    v = (group.rank - root) % group.world  # the rank counted from the root
    out = t.clone() if v == 0 else None
    mask = 1
    while mask < group.world:
        if v < mask and v + mask < group.world:  # holders send to the rank mask places further on
            send(group, (v + mask + root) % group.world, out)
        elif mask <= v < 2 * mask:  # and those ranks receive
            out = recv(group, (v - mask + root) % group.world, t)
        group.rounds += 1
        mask *= 2
    return out


def ring_all_gather(group, chunks):
    """chunks[rank] holds this rank's piece; the others only give their shapes."""
    rank, world = group.rank, group.world
    chunks = list(chunks)
    for step in range(world - 1):
        out, into = (rank - step) % world, (rank - step - 1) % world
        chunks[into] = exchange(group, (rank + 1) % world, chunks[out], (rank - 1) % world, chunks[into])
        group.rounds += 1
    return chunks


def all_gather(group, t):
    return torch.cat(ring_all_gather(group, [t if r == group.rank else t.clone() for r in range(group.world)]))


def all_reduce_star(group, t):
    if group.rank == 0:
        total = t.clone()
        for r in range(1, group.world):  # in rank order, whatever the order of arrival
            total = total + recv(group, r, t)
        total = broadcast_star(group, total)
        group.rounds += group.world - 1
        return total
    send(group, 0, t)
    group.rounds += 1
    return broadcast_star(group, t)


def doubling(group, t, size):
    out, mask = t.clone(), 1
    while mask < size:
        partner = group.rank ^ mask  # flip one bit of the rank
        theirs = exchange(group, partner, out, partner, out)
        out = out + theirs if group.rank < partner else theirs + out
        group.rounds += 1
        mask *= 2
    return out


def all_reduce_doubling(group, t):
    rank, world = group.rank, group.world
    low = 1 << (world.bit_length() - 1)  # the largest power of two not above world
    if rank >= low:  # an extra rank hands its tensor to rank - low, and gets the result back
        send(group, rank - low, t)
        group.rounds += 2
        return recv(group, rank - low, t)
    extra = rank + low < world
    total = doubling(group, t + recv(group, rank + low, t) if extra else t, low)
    if extra:
        send(group, rank + low, total)
        group.rounds += 2
    return total


def ring_reduce_scatter(group, chunks):
    rank, world = group.rank, group.world
    chunks = [c.clone() for c in chunks]
    for step in range(world - 1):
        out, into = (rank - step - 1) % world, (rank - step - 2) % world
        chunks[into] = chunks[into] + exchange(group, (rank + 1) % world, chunks[out], (rank - 1) % world, chunks[into])
        group.rounds += 1
    return chunks  # chunks[rank] is now the sum over every rank


def all_reduce_ring(group, t):
    chunks = list(torch.tensor_split(t.reshape(-1), group.world))
    return torch.cat(ring_all_gather(group, ring_reduce_scatter(group, chunks))).reshape(t.shape)


def check(group):
    """Each rank's input is seeded by its rank, so every rank can compute the right answer alone."""
    inputs = [torch.randn(N, generator=torch.Generator().manual_seed(r)) for r in range(group.world)]
    total = sum(inputs[1:], inputs[0].clone())
    results = {}
    for name, collective in (("star", all_reduce_star), ("doubling", all_reduce_doubling), ("ring", all_reduce_ring)):
        group.messages = group.sent = group.received = group.rounds = 0
        out = collective(group, inputs[group.rank])
        ok = torch.allclose(out, total, atol=1e-5)
        results[name] = (group.messages, group.sent, group.received, group.rounds, ok, out.sum().item())
    return results


def worker(rank, world, port, queue):
    group = connect_mesh(rank, world, port)
    try:
        queue.put((rank, check(group)))
    except Exception as e:
        queue.put((rank, f"{type(e).__name__}: {e}"))
        time.sleep(1)  # keep the sockets open while the others notice


def run(world, port):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(r, world, port, queue)) for r in range(world)]
    for p in workers:
        p.start()
    results = dict(queue.get(timeout=60) for _ in workers)
    for p in workers:
        p.join()
    return [results[r] for r in range(world)]


def report(results):
    print("           messages  rounds   most sent  most received  correct  identical")
    for name in results[0]:
        rows = [r[name] for r in results]
        identical = len({row[5] for row in rows}) == 1
        print(f"{name:>9} {sum(r[0] for r in rows):>9} {max(r[3] for r in rows):>7} {max(r[1] for r in rows):>11,} "
              f"{max(r[2] for r in rows):>14,}  {all(r[4] for r in rows)!s:>7}  {identical!s:>9}")


print(f"all-reduce of {4 * N:,} bytes per rank at world {WORLD}")
report(run(WORLD, PORT))
