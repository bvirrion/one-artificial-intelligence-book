import sys
from pathlib import Path

from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from project import check, documents, last, leak  # noqa: E402

corpus = load_corpus()
docs = documents(corpus, 512, 300, seed=97)
asked = docs.x.clone()
asked[:, -5] = docs.answers  # the code written into the question, before the model answers
mutants = {"the documents": docs, "cut to 128 tokens": last(docs, 128),
           "cut to 400 tokens": last(docs, 400), "needle written twice": leak(docs, corpus.tok),
           "answer in the question": docs._replace(x=asked)}
for name, d in mutants.items():
    print(f"{name}:" + (" pass" if not check(d) else ""))
    for problem in check(d):
        print("  " + problem)
