"""Exercise 8: when do two processes that both send before they read stop? A sender whose peer does not read can
put a bounded number of bytes into the connection: its send buffer and the peer's receive buffer. Measure that
bound on loopback, with 64 KiB asked for each way, by sending without blocking until the kernel refuses; two sides
that each send more than it before reading wait for ever."""
import socket
import time

PORT = 30139


def pair(asked):
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    a = socket.socket()
    for s in (server, a):  # the accepted socket inherits the listening one's sizes
        if asked:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, asked)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, asked)
    server.bind(("127.0.0.1", PORT))
    server.listen(1)
    a.connect(("127.0.0.1", PORT))
    b, _ = server.accept()
    server.close()
    return a, b


def capacity(asked):
    """Bytes a accepts to send while b reads nothing."""
    a, b = pair(asked)
    a.setblocking(False)
    sent, chunk = 0, b"x" * 1024
    for _ in range(3):  # the kernel may move bytes along between tries
        try:
            while True:
                sent += a.send(chunk)
        except BlockingIOError:
            time.sleep(0.05)
    sizes = [a.getsockopt(socket.SOL_SOCKET, o) for o in (socket.SO_SNDBUF, socket.SO_RCVBUF)]
    a.close(), b.close()
    return sent, sizes


for asked in (64 << 10, 0):
    sent, sizes = capacity(asked)
    label = f"asked {asked:,}" if asked else "the defaults"
    print(f"{label:>14}: kernel reports SO_SNDBUF {sizes[0]:,}, SO_RCVBUF {sizes[1]:,};"
          f" {sent:,} bytes go out before a send blocks")
    print(f"{'':>14}  BASE's keys and values, 4,096 bytes a token: {sent // 4096} tokens fit")
