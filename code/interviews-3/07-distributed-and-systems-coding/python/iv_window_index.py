import bisect


class WindowIndex:
    """Global window number -> (file, first token) for windows of T + 1 tokens
    taken with stride T inside each file: no window crosses a file boundary."""

    def __init__(self, file_tokens, T):
        self.T, self.starts = T, [0]
        for n in file_tokens:  # a file of n tokens holds (n - 1) // T windows
            self.starts.append(self.starts[-1] + max(0, (n - 1) // T))

    def __len__(self):
        return self.starts[-1]

    def locate(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        f = bisect.bisect_right(self.starts, i) - 1  # skips files with no window
        return f, (i - self.starts[f]) * self.T
