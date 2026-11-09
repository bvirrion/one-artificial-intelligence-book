import time
import warnings

import torch
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.kv import generate_cached

torch.set_num_threads(1)
model, tok = base_model()
val = load_corpus("base").val[:65_537]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    dynamic = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
for w in caught[:1]:
    print(f"{w.category.__name__}: {str(w.message).splitlines()[0].strip()}")
print(f"{len(caught)} warnings in all; the head is now {type(dynamic.head).__module__}.Linear")


def ms_per_token(m, n=100):
    """Best of five: 100 greedy tokens after a 16-token prompt, one cached step each."""
    ids = torch.tensor([tok.encode("The old house stood at the end of the")])
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        generate_cached(m, ids, n, temperature=0)
        best = min(best, time.perf_counter() - start)
    return 1000 * best / n


for name, m in [("float32", model), ("int8 dynamic", dynamic)]:
    print(f"{name:13s} loss {full_loss(m, val):.4f}, {ms_per_token(m):.2f} ms/token")
