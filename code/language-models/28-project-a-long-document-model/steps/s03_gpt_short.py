import sys
from pathlib import Path

from lab.corpus import load_corpus
from lab.needle import hits, make_needle_docs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import model  # noqa: E402
from project import last  # noqa: E402

corpus, net = load_corpus(), model("short")
docs = make_needle_docs(corpus, 512, 600, seed=95)  # the needle anywhere in 512 tokens
hit = hits(net, last(docs, 128))
print("the short model on the last 128 tokens of 512, the needle anywhere:")
print("code this far back    documents  recall  in the window")
for a, b, shown in ((0, 120, "the whole needle"), (120, 127, "the code, not all"),
                    (127, 256, "nothing"), (256, 512, "nothing")):
    inside = (docs.back >= a) & (docs.back < b)
    print(f"{a:4d} to {b - 1:3d} {int(inside.sum()):20d} {hit[inside].float().mean():7.3f}  {shown}")
