"""Arithmetic coding in integers, after Witten, Neal and Cleary (1987): 32-bit code values,
frequencies that sum to at most 2**16, and a pending count for the middle of the range."""
import numpy as np

BITS = 32
TOP = (1 << BITS) - 1
HALF = 1 << (BITS - 1)
QUARTER = 1 << (BITS - 2)
TOTAL = 1 << 16


def quantise(p, total=TOTAL):
    """Integer frequencies from probabilities: each at least 1, summing to total exactly.
    Returns the cumulative counts, starting at 0."""
    freq = np.floor(np.asarray(p, dtype=np.float64) * (total - len(p))).astype(np.int64) + 1
    freq[np.argmax(freq)] += total - freq.sum()
    return np.concatenate([[0], np.cumsum(freq)])


class Encoder:
    def __init__(self):
        self.low, self.high, self.pending, self.bits = 0, TOP, 0, []

    def _emit(self, bit):
        self.bits += [bit] + [1 - bit] * self.pending
        self.pending = 0

    def encode(self, cum, symbol):
        """Narrow [low, high] to the symbol's share of the cumulative counts cum."""
        span, total = self.high - self.low + 1, int(cum[-1])
        self.high = self.low + span * int(cum[symbol + 1]) // total - 1
        self.low = self.low + span * int(cum[symbol]) // total
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low, self.high = self.low - HALF, self.high - HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                self.pending += 1
                self.low, self.high = self.low - QUARTER, self.high - QUARTER
            else:
                break
            self.low, self.high = 2 * self.low, 2 * self.high + 1

    def finish(self):
        """Two more bits pick a point inside the final interval."""
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        return self.bits


class Decoder:
    def __init__(self, bits):
        self.bits, self.at, self.low, self.high, self.value = bits, 0, 0, TOP, 0
        for _ in range(BITS):
            self.value = 2 * self.value + self._next()

    def _next(self):
        self.at += 1
        return self.bits[self.at - 1] if self.at <= len(self.bits) else 0

    def decode(self, cum):
        """The symbol whose share holds the value; then the encoder's narrowing."""
        span, total = self.high - self.low + 1, int(cum[-1])
        target = ((self.value - self.low + 1) * total - 1) // span
        symbol = int(np.searchsorted(cum, target, side="right")) - 1
        self.high = self.low + span * int(cum[symbol + 1]) // total - 1
        self.low = self.low + span * int(cum[symbol]) // total
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low, self.high = self.low - HALF, self.high - HALF
                self.value -= HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                self.low, self.high = self.low - QUARTER, self.high - QUARTER
                self.value -= QUARTER
            else:
                break
            self.low, self.high = 2 * self.low, 2 * self.high + 1
            self.value = 2 * self.value + self._next()
        return symbol


def to_bytes(bits):
    return np.packbits(np.array(bits, dtype=np.uint8)).tobytes()


def from_bytes(data):
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8)).tolist()
