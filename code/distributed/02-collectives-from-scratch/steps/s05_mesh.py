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


def check(group):
    """Every rank sends its rank number to every other rank, and reads theirs."""
    heard = []
    for other in sorted(group.peers):
        heard.append(int(exchange(group, other, torch.tensor([group.rank]), other, torch.tensor([0])).item()))
    return f"called {list(range(group.rank))}, accepted {list(range(group.rank + 1, group.world))}, heard from {heard}"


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


for rank, line in enumerate(run(WORLD, PORT)):
    print(f"rank {rank}: {line}")
