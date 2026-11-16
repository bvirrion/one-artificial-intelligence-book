"""Retrieval over the corpus, as built in Book 5: each question answered by the closest
paragraph, with the chapter it came from. Four questions, read by eye."""
from lab import retrieval
from lab.corpus import load_documents

vectors = retrieval.load_vectors()
paragraphs, source = [], []
for _, doc, text in load_documents("base"):
    for p in text.split("\n\n"):
        if 200 < len(p) < 2000:
            paragraphs.append(p)
            source.append(doc)
index = retrieval.ExactIndex().build(retrieval.embed_paragraphs(paragraphs, vectors, a=1e-3))
for question in ("Why do plates move on the surface of the Earth?",
                 "What does a market maker earn and what risk does it carry?",
                 "What is a prime number?",
                 "What happens to light when it passes from air into water?"):
    top = index.search(retrieval.embed_paragraphs([question], vectors, a=1e-3), 1)[0, 0]
    print(f"{question}\n  -> {source[top]}\n     {paragraphs[top][:60]}...")
