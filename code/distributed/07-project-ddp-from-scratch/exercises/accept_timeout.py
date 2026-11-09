"""Exercise 6: rank 0's accept with a deadline, for a worker that never arrives."""
import multiprocessing as mp
import socket
import struct
import time

from lab.ddp import Group, PeerLost, _read, connect

PORT, DEADLINE = 29652, 2


def connect_with_deadline(rank, world, port, timeout=None):
    if rank != 0:
        return connect(rank, world, port, timeout)
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port))
    server.listen(world)
    server.settimeout(DEADLINE)  # accept now gives up after DEADLINE seconds
    peers = {}
    try:
        for _ in range(world - 1):
            conn, _addr = server.accept()
            peers[struct.unpack("!i", _read(conn, 4))[0]] = conn
    except TimeoutError as e:
        missing = sorted(set(range(1, world)) - set(peers))
        raise PeerLost(f"ranks {missing} did not connect within {DEADLINE} s") from e
    finally:
        server.close()
    for conn in peers.values():
        conn.settimeout(timeout)  # an accepted socket starts blocking: give it the caller's timeout
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return Group(rank, world, peers)


def worker(rank, queue):
    if rank == 2:
        return  # gone before it connects
    start = time.perf_counter()
    try:
        group = connect_with_deadline(rank, 3, PORT, timeout=10)
        if rank == 1:
            _read(group.peers[0], 1)  # wait for rank 0, who will never send
    except PeerLost as error:  # a dead peer shows as an end of file or as a reset, whichever comes first
        said = "connection closed" if isinstance(error.__cause__, ConnectionResetError) else error
        queue.put((rank, f"PeerLost: {said} (after {time.perf_counter() - start:.0f} s)"))


ctx = mp.get_context("fork")
queue = ctx.Queue()
procs = [ctx.Process(target=worker, args=(r, queue)) for r in range(3)]
for p in procs:
    p.start()
for rank, outcome in sorted(queue.get(timeout=60) for _ in range(2)):
    print(f"rank {rank}: {outcome}")
for p in procs:
    p.join()
