import sys
from pathlib import Path

from lab.corpus import load_corpus
from lab.needle import hits
from lab.retrieval import load_vectors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import model  # noqa: E402
from project import documents, retrieve  # noqa: E402

corpus, net, vectors = load_corpus(), model("short"), load_vectors()
tok = corpus.tok
print("retrieval: chunks of 64 tokens every 32, the closest to the question by word vectors,")
print("then the document's last 64 tokens: one window of 128 for the short model")
print("    L  chunks  needle in the chunk  recall  when found  when not")
for L in (256, 512, 1024):
    docs = documents(corpus, L, 300, seed=97)
    window, best = retrieve(docs, tok, vectors)
    found = ((window.x[:, :64] == docs.answers[:, None]).any(1))
    hit = hits(net, window)
    print(f"{L:5d} {(L - 9 - 64) // 32 + 1:7d} {found.float().mean():20.3f} "
          f"{hit.float().mean():7.3f} {hit[found].float().mean():11.3f} "
          f"{hit[~found].float().mean() if (~found).any() else float('nan'):9.3f}")
docs = documents(corpus, 512, 300, seed=97)
window, best = retrieve(docs, tok, vectors)
miss = int((~(window.x[:, :64] == docs.answers[:, None]).any(1)).nonzero()[0])
print("a chunk chosen instead:", repr(tok.decode(window.x[miss, :64].tolist())[:60]))
