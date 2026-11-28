"""Run one function on every rank of a lab.collectives mesh, one thread per rank, on 127.0.0.1."""

import random
import socket
import threading

from lab import collectives as C


def free_base(world):
    for _ in range(200):
        base, socks = random.randint(20000, 32000), []  # below Linux's ephemeral range (32768 and up)
        try:
            for r in range(world):
                s = socket.socket()
                socks.append(s)
                s.bind(("127.0.0.1", base + r))
            return base
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()
    raise RuntimeError("no free port range")


def run(world, fn, timeout=30):
    """fn(group) on every rank; returns the list of results in rank order, re-raising the first error."""
    port, out, errs = free_base(world), [None] * world, []

    def worker(r):
        try:
            group = C.connect_mesh(r, world, port, timeout=timeout)
            out[r] = fn(group)
            for conn in group.peers.values():
                conn.close()
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout + 30)
    if errs:
        raise errs[0]
    return out


class Counting:
    """send/recv/exchange that tally bytes sent across node boundaries (rank // per_node)."""

    def __init__(self, per_node):
        self.per_node, self.cross, self.msgs, self.lock = per_node, 0, 0, threading.Lock()

    def _note(self, group, peer, t):
        if group.rank // self.per_node != peer // self.per_node:
            with self.lock:
                self.cross += t.numel() * t.element_size()
                self.msgs += 1  # messages across the boundary: steps on the slow link

    def send(self, group, peer, t):
        self._note(group, peer, t)
        C.send(group, peer, t)

    def recv(self, group, peer, like):
        return C.recv(group, peer, like)

    def exchange(self, group, to, t, frm, like):
        self._note(group, to, t)
        return C.exchange(group, to, t, frm, like)
