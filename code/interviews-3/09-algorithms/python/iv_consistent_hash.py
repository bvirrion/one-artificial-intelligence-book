import bisect
import hashlib


def h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


class Ring:
    """Consistent hashing: each server owns `vnodes` points on a ring of 64-bit
    hashes, and a key goes to the first point clockwise from its hash. Adding
    or removing a server moves only the keys of the arcs it gains or loses."""

    def __init__(self, servers, vnodes=100):
        self.vnodes, self.points = vnodes, []  # sorted (hash, server)
        for s in servers:
            self.add(s)

    def add(self, server):
        for v in range(self.vnodes):
            bisect.insort(self.points, (h(f"{server}#{v}"), server))

    def remove(self, server):
        self.points = [p for p in self.points if p[1] != server]

    def owner(self, key):
        i = bisect.bisect(self.points, (h(key), ""))
        return self.points[i % len(self.points)][1]  # past the last: wrap round
