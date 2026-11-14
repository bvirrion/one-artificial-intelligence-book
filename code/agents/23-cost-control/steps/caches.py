"""Two caches in front of a model: one keyed by the request's exact text, and one that answers
a request with the stored answer of the nearest earlier request, if near enough."""
import numpy as np
from lab.memory import embed
from lab.tasks import grade_task

DIM = 4096  # buckets of the hashed words: few enough collisions for this traffic


class ResponseCache:
    def __init__(self):
        self.store = {}

    def get(self, prompt):
        return (prompt, self.store[prompt]) if prompt in self.store else None

    def put(self, prompt, answer):
        self.store[prompt] = answer


def serve(tasks, table, cache):
    """Each request from the cache if it has an answer, else from the model, then stored.
    Accuracy, dollars a million requests, hit rate, and the hits that were wrong where the
    model's own answer would have been right: (request, the request stored, its answer)."""
    right = cost = hits = 0
    wrong = []
    for t in tasks:
        found = cache.get(t.prompt)
        if found is None:
            a = table[t.prompt]
            cost, right = cost + a["cost"], right + grade_task(t, a["text"])
            cache.put(t.prompt, a)
            continue
        key, a = found
        hits, ok = hits + 1, grade_task(t, a["text"])
        right += ok
        if not ok and grade_task(t, table[t.prompt]["text"]):
            wrong.append((t, key, a["text"].strip()))
    n = len(tasks)
    return right / n, cost * 1e6 / n, hits / n, wrong


class SemanticCache(ResponseCache):
    """Nearest by the cosine of chapter 11's STAND-IN embedding, if at least threshold (less a
    rounding error, so that 1.0 means the same words)."""
    def __init__(self, threshold):
        super().__init__()
        self.threshold, self.keys, self.vectors = threshold, [], []

    def get(self, prompt):
        if not self.keys:
            return None
        sims = np.array(self.vectors) @ embed([prompt], DIM)[0]
        best = int(sims.argmax())
        near = sims[best] >= self.threshold - 1e-6
        return (self.keys[best], self.store[self.keys[best]]) if near else None

    def put(self, prompt, answer):
        super().put(prompt, answer)
        self.keys.append(prompt)
        self.vectors.append(embed([prompt], DIM)[0])
