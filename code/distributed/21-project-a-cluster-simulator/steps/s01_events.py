"""Stage 1: an event loop. A heap of (time, order, count, kind, data): the clock jumps to the earliest event; at the
same time, the lower order goes first, then the event added first. A limit on events turns a loop that no longer
moves the clock into an error."""
import heapq


class Clock:
    def __init__(self, limit=1_000_000):
        self.now, self.heap, self.added, self.handled, self.limit = 0.0, [], 0, 0, limit

    def at(self, time, kind, data=None, order=1):
        assert time >= self.now, f"an event in the past: {kind} at {time} < {self.now}"
        heapq.heappush(self.heap, (time, order, self.added, kind, data))
        self.added += 1

    def next(self):
        self.handled += 1
        if self.handled > self.limit:
            raise RuntimeError(f"the clock is stuck at {self.now:.6g} h after {self.limit:,} events")
        self.now, _, _, kind, data = heapq.heappop(self.heap)
        return kind, data


if __name__ == "__main__":
    clock = Clock()
    clock.at(2.0, "segment ends")
    clock.at(2.0, "machine 7 fails", order=0)  # added later, at the same time: a failure still goes first
    clock.at(1.5, "machine 3 fails", order=0)
    while clock.heap:
        kind, _ = clock.next()
        print(f"{clock.now:4.1f} h  {kind}")
    clock = Clock(limit=100_000)  # two jobs at the same instant, each waiting for the other to go first
    clock.at(5.0, "job a")
    clock.at(5.0, "job b")
    try:
        while clock.heap:
            kind, _ = clock.next()
            clock.at(clock.now, "job b" if kind == "job a" else "job a")  # "after you": at the same time again
    except RuntimeError as e:
        print("RuntimeError:", e)
