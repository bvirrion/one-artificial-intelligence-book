"""8 MiB over loopback TCP, sent as one sendall or as sendall calls of 64 kB, 4 kB and 512 B;
the receiver acknowledges with one byte when all has arrived. Measured on the laptop."""
import multiprocessing as mp
import socket

import common  # noqa: F401
from lab.timing import interleave

TOTAL = 8 * 2**20
CHUNKS, ROUNDS, REPEAT, WARMUP = (TOTAL, 65536, 4096, 512), 7, 7, 3


def sink(listener, rounds):
    conn, _ = listener.accept()
    buf = memoryview(bytearray(2**20))
    for _ in range(rounds):
        got = 0
        while got < TOTAL:
            got += conn.recv_into(buf)
        conn.sendall(b"!")
    conn.close()


def main():
    listener = socket.create_server(("127.0.0.1", 0))
    rounds = len(CHUNKS) * (WARMUP + ROUNDS * REPEAT)
    server = mp.get_context("fork").Process(target=sink, args=(listener, rounds))
    server.start()
    sock = socket.create_connection(listener.getsockname())
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    data = memoryview(bytearray(TOTAL))

    def send(chunk):
        for i in range(0, TOTAL, chunk):
            sock.sendall(data[i:i + chunk])
        sock.recv(1)
    times = interleave({c: (lambda c=c: send(c)) for c in CHUNKS}, rounds=ROUNDS, repeat=REPEAT, warmup=WARMUP)
    sock.close()
    server.join()
    base = times[TOTAL].median
    print(f"{'chunk':>9s} {'calls':>6s} {'ms':>7s} {'GB/s':>6s} {'us per extra call':>18s}")
    for c, t in times.items():
        calls = TOTAL // c
        extra = (t.median - base) / (calls - 1) * 1e6 if calls > 1 else 0.0
        print(f"{c:9,d} {calls:6d} {1e3 * t.median:7.2f} {TOTAL / t.median / 1e9:6.2f} {extra:18.2f}")


if __name__ == "__main__":
    main()
