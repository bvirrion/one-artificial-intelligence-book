class StopStream:
    """Streams generated text, cut before the first stop string, even when a stop
    string is split across several tokens."""

    def __init__(self, stops):
        self.stops, self.text, self.sent, self.stopped = stops, "", 0, False

    def push(self, piece):
        """Add newly decoded text; return what can safely be shown now."""
        self.text += piece
        hits = [i for i in (self.text.find(s) for s in self.stops) if i >= 0]
        if hits:
            self.stopped = True
            return self._emit(min(hits))
        # hold back a tail that could still grow into a stop string
        ends = self.text.endswith
        tails = [k for s in self.stops for k in range(1, len(s)) if ends(s[:k])]
        hold = max(tails, default=0)
        return self._emit(len(self.text) - hold)

    def _emit(self, end):
        out, self.sent = self.text[self.sent : end], max(self.sent, end)
        return out
