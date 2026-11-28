"""A caching allocator, simulated. Requests are rounded up to 512 bytes and cut from segments
reserved from the device; a freed block stays cached for the next request and is merged
with free neighbours; segments go back to the device only when it runs out."""
ROUND, MIB = 512, 1 << 20


class OutOfMemory(RuntimeError):
    pass


def segment_size(size):
    """Up to 1 MiB: a 2 MiB segment shared by small blocks. Under 10 MiB: a 20 MiB segment.
    Larger: the request rounded up to 2 MiB."""
    if size <= MIB:
        return 2 * MIB
    return 20 * MIB if size < 10 * MIB else -(-size // (2 * MIB)) * 2 * MIB


class Allocator:
    def __init__(self, capacity):
        self.capacity, self.segments, self.live, self.device_calls = capacity, [], {}, 0

    def reserved(self):
        return sum(b[0] for seg in self.segments for b in seg["blocks"])

    def allocated(self):
        return sum(b[0] for seg in self.segments for b in seg["blocks"] if not b[1])

    def malloc(self, tag, nbytes):
        size, small = -(-nbytes // ROUND) * ROUND, nbytes <= MIB
        fits = [(seg, b) for seg in self.segments if seg["small"] == small
                for b in seg["blocks"] if b[1] and b[0] >= size]
        if not fits:
            new = segment_size(size)
            if self.reserved() + new > self.capacity:          # hand back empty segments
                self.segments = [s for s in self.segments
                                 if not all(b[1] for b in s["blocks"])]
            if self.reserved() + new > self.capacity:
                free = [b[0] / MIB for s in self.segments for b in s["blocks"] if b[1]]
                raise OutOfMemory(
                    f"Tried to allocate {size / MIB:.2f} MiB; capacity "
                    f"{self.capacity / MIB:.2f} MiB, {self.allocated() / MIB:.2f} MiB in use,"
                    f"\n{sum(free):.2f} MiB reserved but free, the largest free block "
                    f"{max(free + [0]):.2f} MiB")
            self.segments.append({"small": small, "blocks": [[new, True]]})
            self.device_calls += 1
            fits = [(self.segments[-1], self.segments[-1]["blocks"][0])]
        seg, block = min(fits, key=lambda f: f[1][0])          # best fit
        i = seg["blocks"].index(block)
        if block[0] > size:                                    # split off the rest
            seg["blocks"].insert(i + 1, [block[0] - size, True])
            block[0] = size
        block[1] = False
        self.live[tag] = (seg, block)

    def free(self, tag):
        seg, block = self.live.pop(tag)
        block[1] = True
        blocks, merged = seg["blocks"], []
        for b in blocks:                                       # merge free neighbours
            if merged and merged[-1][1] and b[1]:
                merged[-1][0] += b[0]
            else:
                merged.append(b)
        seg["blocks"] = merged
