import heapq


class TTLCache:
    """At most `capacity` entries, each expiring `ttl` seconds after it was set.
    When full, an expired entry goes first, else the one expiring soonest.
    A heap of (expiry, key) with lazy deletion: stale heap rows are skipped."""

    def __init__(self, capacity, ttl, clock):
        self.cap, self.ttl, self.clock = capacity, ttl, clock
        self.data, self.heap = {}, []  # key -> (expiry, value)

    def get(self, key):
        e = self.data.get(key)
        if e is None or e[0] <= self.clock():
            self.data.pop(key, None)  # an expired entry is never returned
            return None
        return e[1]

    def set(self, key, value):
        expiry = self.clock() + self.ttl
        if key not in self.data and len(self.data) >= self.cap:
            self._evict()
        self.data[key] = (expiry, value)
        heapq.heappush(self.heap, (expiry, key))

    def _evict(self):
        while self.heap:
            expiry, key = heapq.heappop(self.heap)
            if key in self.data and self.data[key][0] == expiry:  # not stale
                del self.data[key]
                return
