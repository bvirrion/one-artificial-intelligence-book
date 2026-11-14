"""A measured selector: it reads what a model is shown of each tool, its name and description,
and scores them against the request by meaning, with Book 5's word vectors, and by shared rare
words, with BM25 (Book 15), plurals cut to their stem."""
import re

import numpy as np
from lab.rag import BM25Index
from lab.retrieval import embed_paragraphs, load_vectors

VECTORS = load_vectors()


def stem(text: str) -> str:
    return " ".join(w[:-1] if w.endswith("s") and len(w) > 3 else w
                    for w in re.findall(r"[a-z0-9]+", text.lower()))


class Selector:
    def __init__(self, schemas, lexical=0.5):
        self.names, self.lexical = [s["name"] for s in schemas], lexical
        texts = [s["name"].replace("_", " ") + ". " + s["description"] for s in schemas]
        self.vectors = embed_paragraphs(texts, VECTORS)
        self.bm25 = BM25Index().build([stem(t) for t in texts])

    def scores(self, request: str) -> np.ndarray:
        words = self.bm25.scores(stem(request))
        meaning = self.vectors @ embed_paragraphs([request], VECTORS)[0]
        return meaning + self.lexical * words / max(words.max(), 1e-9)

    def pick(self, request: str) -> str:
        return self.names[int(np.argmax(self.scores(request)))]
