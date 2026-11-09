import sys
from pathlib import Path

from lab.corpus import load_corpus
from lab.needle import hits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import model  # noqa: E402
from project import DESIGNS, check, documents, last, leak  # noqa: E402

corpus = load_corpus()
docs = documents(corpus, 512, 300, seed=97)
leaky = leak(docs, corpus.tok, back=64)
print("300 documents of 512 tokens, the needle also written 64 tokens before the question")
print("design      clean  leaky")
nets = {d: model("long", d) for d in DESIGNS} | {"truncated": model("short")}
for name, net in nets.items():
    a, b = (last(x, 128) if name == "truncated" else x for x in (docs, leaky))
    print(f"{name:9s} {hits(net, a).float().mean():7.3f} {hits(net, b).float().mean():6.3f}")
print("checks on the leaky documents:")
for problem in check(leaky):
    print("  " + problem)
