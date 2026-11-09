from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.needle import SYMBOLS, hits, make_needle_docs

model, tok = base_model("base")
corpus = load_corpus()
docs = make_needle_docs(corpus, T=128, n=400, seed=1)
i = next(i for i, w in enumerate(docs.where.tolist()) if w < 32)  # a needle far back
x, where, n = docs.x[i].tolist(), docs.where[i].item(), len(tok.encode(" The code is #@."))
print(f"window {i}: {len(x)} tokens, the needle at {where}, the question at the end")
print("  needle   ", repr(tok.decode(x[where : where + n])))
print("  after it ", repr(tok.decode(x[where + n : where + n + 16])))
print("  question ", repr(tok.decode(x[-8:])), "-> the model must predict",
      repr(tok.decode([docs.answers[i].item()])))
hit = hits(model, docs)
guess = model(docs.x[:64])[:, -2].argmax(-1)
print(f"the base model on 400 windows: recall {hit.float().mean():.3f}"
      f" (a guess among the codes: {1 / len(SYMBOLS):.2f})")
print("  its first guesses:", " ".join(repr(tok.decode([t])) for t in guess[:12].tolist()))
