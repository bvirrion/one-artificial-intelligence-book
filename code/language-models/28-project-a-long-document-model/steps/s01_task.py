import sys
from pathlib import Path

from lab.corpus import load_corpus
from lab.needle import make_needle_docs, sentence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from project import NEAR, check, documents  # noqa: E402

corpus = load_corpus()
tok = corpus.tok
print(f"the needle, {len(sentence(tok, 0))} tokens: {tok.decode(sentence(tok, 0))!r}")
print(f"the question, {len(sentence(tok))} tokens: {tok.decode(sentence(tok))!r}")
docs = documents(corpus, 512, 300, seed=97)
text = tok.decode(docs.x[150, :-1].tolist())  # the last input, the code, is read after answering
at = text.index(" The code is")
print(f"one document of 512 tokens, {len(text):,} characters; the needle at character {at}:")
print(f"  ...{text[at - 50 : at + 30]!r}...")
print(f"  ...{text[-60:]!r} -> {tok.decode([docs.answers[150].item()])!r}")
for L in (256, 512, 1024):
    docs = documents(corpus, L, 300, seed=97)
    back = docs.back.float()
    print(f"L = {L:4d}: {len(docs.x)} documents, the code {back.min():.0f} to {back.max():.0f} "
          f"tokens before the question, checks: {check(docs) or 'pass'}")
print("depths of the needle, as a share of the room:", NEAR)
anywhere = make_needle_docs(corpus, 512, 300, seed=97)
print("the same checks on needles placed anywhere in 512 tokens:")
for problem in check(anywhere):
    print("  " + problem)
