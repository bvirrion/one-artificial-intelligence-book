"""Exercise: the two questions retrieval got wrong, rewritten in the words of the chapter that
answers them. Which chapter does each version now return?"""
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
for question in ("What is a prime number?",
                 "Which whole numbers have no divisor other than one and themselves?",
                 "What happens to light when it passes from air into water?",
                 "Why does a ray of light bend at the surface between air and water?"):
    top = index.search(retrieval.embed_paragraphs([question], vectors, a=1e-3), 3)[0]
    found = [source[t].split("/")[0] + "/" + source[t].split("/")[-1] for t in top]
    print(f"{question}\n  -> " + ", ".join(found))
