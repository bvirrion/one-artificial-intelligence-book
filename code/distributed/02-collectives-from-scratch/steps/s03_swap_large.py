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


def pair(rank, port, timeout=3):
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


def worker(rank, port, nbytes, results):
    conn = pair(rank, port)
    mine = torch.full((nbytes // 4,), float(rank))
    try:
        send_frame(conn, mine)  # both ranks send first ...
    except TimeoutError:
        results.put((rank, f"rank {rank} gave up after 3 s, still sending"))
        time.sleep(1)  # keep the socket open until the other rank has given up too
        raise SystemExit(1) from None
    theirs = recv_frame(conn)  # ... then both receive
    results.put((rank, f"rank {rank} received {4 * theirs.numel():,} bytes from rank {theirs[0].item():.0f}"))


def swap(nbytes, port):
    ctx = mp.get_context("fork")
    results = ctx.Queue()
    workers = [ctx.Process(target=worker, args=(r, port, nbytes, results)) for r in range(2)]
    for p in workers:
        p.start()
    for p in workers:
        p.join()
    lines = sorted(results.get() for _ in range(results.qsize()))
    return [text for _, text in lines], [p.exitcode for p in workers]


for name in ("tcp_wmem", "tcp_rmem"):  # Linux: the smallest, first and largest buffer of a TCP socket, in bytes
    print(name, open(f"/proc/sys/net/ipv4/{name}").read().split())
for i, nbytes in enumerate((1_000, 1_000_000, 8_000_000)):
    lines, codes = swap(nbytes, PORT + i)
    print(f"{nbytes:,} bytes each way, exit codes {codes}")
    for line in lines:
        print("   ", line)
