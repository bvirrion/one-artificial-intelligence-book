import multiprocessing as mp
import socket
import struct
import time

import torch

PORT = 29530


def send_frame(conn, tensor):
    payload = tensor.numpy().tobytes()
    conn.sendall(struct.pack("!q", len(payload)) + payload)  # 8 bytes of length, then the bytes


def read_exactly(conn, n):
    chunks = []
    while n:
        chunk = conn.recv(n)
        if not chunk:
            raise ConnectionError("the other side closed the connection")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def recv_frame(conn):
    n = struct.unpack("!q", read_exactly(conn, 8))[0]
    return torch.frombuffer(bytearray(read_exactly(conn, n)), dtype=torch.float32)


def pair(rank, port, timeout=10):
    """Rank 0 waits for rank 1 to call; both get one socket to the other."""
    if rank == 0:
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", port))
        server.listen(1)
        server.settimeout(timeout)
        conn, _ = server.accept()
        server.close()
    else:
        for _ in range(500):
            try:
                conn = socket.create_connection(("127.0.0.1", port))
                break
            except ConnectionRefusedError:
                time.sleep(0.01)
    conn.settimeout(timeout)
    return conn


def worker(rank, port):
    conn = pair(rank, port)
    if rank == 0:
        send_frame(conn, torch.arange(1000, dtype=torch.float32))
    else:
        t = recv_frame(conn)
        print(f"rank 1 received {t.numel()} floats, {4 * t.numel()} bytes, sum {t.sum().item():.0f}")


ctx = mp.get_context("fork")
workers = [ctx.Process(target=worker, args=(r, PORT)) for r in range(2)]
for p in workers:
    p.start()
for p in workers:
    p.join()
print("exit codes:", [p.exitcode for p in workers])
