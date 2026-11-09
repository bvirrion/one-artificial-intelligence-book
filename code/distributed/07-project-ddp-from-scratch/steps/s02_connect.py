import multiprocessing as mp
import socket
import struct
import time


class PeerLost(Exception):
    pass


class Group:
    def __init__(self, rank, world, peers):
        self.rank, self.world, self.peers = rank, world, peers


def connect(rank, world, port, timeout=None):
    """Join a group of `world` processes on this machine. timeout=None waits forever on a silent peer."""
    if rank == 0:
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", port))
        server.listen(world)
        peers = {}
        for _ in range(world - 1):
            conn, _addr = server.accept()
            peers[struct.unpack("!i", _read(conn, 4))[0]] = conn
        server.close()
    else:
        for _ in range(500):
            try:
                conn = socket.create_connection(("127.0.0.1", port))
                break
            except ConnectionRefusedError:
                time.sleep(0.01)
        else:
            raise PeerLost("rank 0 never came up")
        conn.sendall(struct.pack("!i", rank))
        peers = {0: conn}
    for conn in peers.values():
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(timeout)
    return Group(rank, world, peers)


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


PORT = 29640


def worker(rank, world, port, queue):
    group = connect(rank, world, port, timeout=10)
    if rank == 0:  # rank 0 knows each peer by the rank it sent, not by the order it arrived in
        queue.put((rank, [_recv(group.peers[r]).decode() for r in sorted(group.peers)]))
    else:
        _send(group.peers[0], f"hello from rank {rank} of {world}".encode())
        queue.put((rank, None))


def run(world, port, target=worker):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = sorted(queue.get(timeout=300) for _ in procs)
    for p in procs:
        p.join()
    return results


print(f"rank 3 introduces itself with the 4 bytes {struct.pack('!i', 3)!r}")
for message in run(4, PORT)[0][1]:
    print(f"rank 0 received: {message}")
