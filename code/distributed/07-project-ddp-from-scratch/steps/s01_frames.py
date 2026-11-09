import multiprocessing as mp
import socket
import struct


class PeerLost(Exception):
    pass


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


def raw(conn):
    conn.sendall(bytes(1_000_000))  # a million bytes, with nothing to say where they end


def echo(conn):
    for _ in range(3):
        _send(conn, str(len(_recv(conn))).encode())  # answer each frame with its length


ctx = mp.get_context("fork")
mine, theirs = socket.socketpair()
other = ctx.Process(target=raw, args=(theirs,))
other.start()
got = len(mine.recv(1_000_000))
print(f"one recv of a 1,000,000-byte message returned {'all of it' if got == 1_000_000 else 'only part of it'}")
_read(mine, 1_000_000 - got)  # the rest, read until it is all here
other.join()
other = ctx.Process(target=echo, args=(theirs,))
other.start()
for payload in (b"", b"hello", bytes(1_000_000)):
    _send(mine, payload)
    print(f"sent a frame of {len(payload):>9,} bytes; the other process read {int(_recv(mine)):>9,}")
other.join()
