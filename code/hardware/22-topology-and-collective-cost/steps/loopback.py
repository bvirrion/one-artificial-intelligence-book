"""Runs a function on `world` processes of this machine joined by lab.collectives' Mesh: one
loopback TCP socket per pair. Every listener binds port 0, so the kernel picks free ports;
the parent creates them before it forks, and each rank connects to the lower ranks' ports."""
import multiprocessing as mp
import socket
import struct

from lab.collectives import Mesh


def _mesh(rank, world, listeners):
    peers = {}
    for other in range(rank):
        conn = socket.create_connection(listeners[other].getsockname())
        conn.sendall(struct.pack("!i", rank))
        peers[other] = conn
    for _ in range(rank + 1, world):
        conn, _ = listeners[rank].accept()
        peers[struct.unpack("!i", conn.recv(4, socket.MSG_WAITALL))[0]] = conn
    for conn in peers.values():
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return Mesh(rank, world, peers)


def _rank(rank, world, listeners, fn, pipe):
    group = _mesh(rank, world, listeners)
    result = fn(group)
    if rank == 0:
        pipe.send(result)
    for conn in group.peers.values():
        conn.close()


def run(world, fn):
    """fn(group) on every rank; returns rank 0's result."""
    listeners = [socket.create_server(("127.0.0.1", 0), backlog=world) for _ in range(world)]
    ctx = mp.get_context("fork")
    here, there = ctx.Pipe()
    procs = [ctx.Process(target=_rank, args=(r, world, listeners, fn, there))
             for r in range(world)]
    for p in procs:
        p.start()
    result = here.recv()
    for p in procs:
        p.join()
    for s in listeners:
        s.close()
    return result
