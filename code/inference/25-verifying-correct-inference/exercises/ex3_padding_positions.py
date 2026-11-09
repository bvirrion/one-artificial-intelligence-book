"""Exercise 3: where the right-padded batch differs from the model, position by position."""
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.verify import ALLOWED, full, padded

model, tok = base_model()
ids = load_corpus("base").val[80_000:80_064][None]
a, b = full(model)(ids), padded(model)(ids)
for t in range(12):
    same = a[t, ALLOWED].argmax() == b[t, ALLOWED].argmax()
    print(f"position {t:2}: largest difference {(a[t] - b[t]).abs().max():.1e}, same top token {bool(same)}")
