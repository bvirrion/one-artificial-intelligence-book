import heapq


class Leaderboard:
    """Scores that change; top(k) returns the k best (score, id), ties to the
    smaller id. A max-heap of every (score, id) ever set, with lazy deletion:
    a row whose score is no longer current is discarded when it surfaces."""

    def __init__(self):
        self.score, self.heap = {}, []

    def set(self, ident, score):
        self.score[ident] = score
        heapq.heappush(self.heap, (-score, ident))
        if len(self.heap) > 2 * len(self.score) + 16:  # too much garbage
            self.heap = [(-s, i) for i, s in self.score.items()]
            heapq.heapify(self.heap)

    def top(self, k):
        out, seen = [], set()
        while self.heap and len(out) < k:
            neg, i = heapq.heappop(self.heap)
            if self.score.get(i) == -neg and i not in seen:  # current, and first
                seen.add(i)
                out.append((neg, i))
        for row in out:  # the live rows go back for the next query
            heapq.heappush(self.heap, row)
        return [(-neg, i) for neg, i in out]
