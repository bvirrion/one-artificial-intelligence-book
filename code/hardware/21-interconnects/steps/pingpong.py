"""Ping-pong between two processes on this machine: a message of n bytes sent, the same n
bytes sent back, and half the round trip taken as the one-way time. Two transports: a
loopback TCP socket on a port the kernel picks, and a shared-memory buffer with a flag."""
import multiprocessing as mp
import socket
from multiprocessing import shared_memory

import numpy as np
from lab.timing import measure

CAP = 8 * 2**20


def recv_exactly(sock, view):
    """Fills view from sock; returns the number of recv calls it took."""
    got = calls = 0
    while got < len(view):
        got += sock.recv_into(view[got:])
        calls += 1
    return calls


def _echo(listener, sizes, repeat):
    conn, _ = listener.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    buf = memoryview(bytearray(CAP))
    for n in sizes:
        for _ in range(repeat(n)):
            recv_exactly(conn, buf[:n])
            conn.sendall(buf[:n])
    conn.close()


def tcp(sizes, repeat, warmup=3):
    """{n: one-way seconds (median)} and {n: recv calls per message (median)} over TCP."""
    listener = socket.create_server(("127.0.0.1", 0))      # port 0: the kernel picks a free one
    server = mp.get_context("fork").Process(
        target=_echo, args=(listener, sizes, lambda n: repeat(n) + warmup))
    server.start()
    sock = socket.create_connection(listener.getsockname())
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    data, back = memoryview(bytearray(CAP)), memoryview(bytearray(CAP))
    times, calls = {}, {}
    for n in sizes:
        counts = []

        def trip(n=n, counts=counts):
            sock.sendall(data[:n])
            counts.append(recv_exactly(sock, back[:n]))
        times[n] = measure(trip, repeat=repeat(n), warmup=warmup).median / 2
        calls[n] = float(np.median(counts))
    sock.close()
    server.join()
    listener.close()
    return times, calls


def _mirror(shm, sizes, repeat):
    flag = np.ndarray((1,), np.int64, buffer=shm.buf)
    data = np.ndarray((CAP,), np.uint8, buffer=shm.buf, offset=64)
    mine = np.empty(CAP, np.uint8)
    for n in sizes:
        for _ in range(repeat(n)):
            while flag[0] != 1:                    # spin: the other process is on another core
                pass
            mine[:n] = data[:n]                    # copy out: received
            data[:n] = mine[:n]                    # copy in: the reply
            flag[0] = 2


def _ping(region, sizes, repeat, warmup):
    flag = np.ndarray((1,), np.int64, buffer=region.buf)
    data = np.ndarray((CAP,), np.uint8, buffer=region.buf, offset=64)
    src, dst = np.ones(CAP, np.uint8), np.empty(CAP, np.uint8)
    times = {}
    for n in sizes:
        def trip(n=n):
            data[:n] = src[:n]                     # copy in: sent
            flag[0] = 1
            while flag[0] != 2:
                pass
            dst[:n] = data[:n]                     # copy out: the reply received
        times[n] = measure(trip, repeat=repeat(n), warmup=warmup).median / 2
    return times


def shm(sizes, repeat, warmup=3):
    """{n: one-way seconds (median)} through a shared buffer and a flag: two copies a way."""
    region = shared_memory.SharedMemory(create=True, size=64 + CAP)
    region.buf[:8] = bytes(8)                      # the flag starts at 0
    server = mp.get_context("fork").Process(
        target=_mirror, args=(region, sizes, lambda n: repeat(n) + warmup))
    server.start()
    times = _ping(region, sizes, repeat, warmup)
    server.join()
    region.close()
    region.unlink()
    return times
