class ClockCache:
    """Second-chance (CLOCK) eviction: slots in a circle, a reference bit per
    slot set on every hit. To evict, the hand sweeps: a set bit is cleared
    and the slot spared once; the first clear bit is the victim. O(1) per
    hit, amortised O(1) per miss, no list reordering on hits."""

    def __init__(self, capacity, load):
        self.load, self.cap = load, capacity
        self.keys, self.ref, self.where = [], [], {}  # slot -> key, bit; key -> slot
        self.hand, self.values, self.misses = 0, {}, 0

    def get(self, key):
        if key in self.where:
            self.ref[self.where[key]] = True
            return self.values[key]
        self.misses += 1
        value = self.load(key)
        if len(self.keys) < self.cap:
            slot = len(self.keys)
            self.keys.append(key)
            self.ref.append(False)
        else:
            while self.ref[self.hand]:  # second chance
                self.ref[self.hand] = False
                self.hand = (self.hand + 1) % self.cap
            slot = self.hand
            old = self.keys[slot]
            del self.where[old], self.values[old]
            self.keys[slot] = key
            self.hand = (self.hand + 1) % self.cap
        self.where[key], self.values[key] = slot, value
        return value
