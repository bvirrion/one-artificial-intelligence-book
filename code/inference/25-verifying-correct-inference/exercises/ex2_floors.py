"""Exercise 2: the float32 floor of BASE and of LATENCY against float64, and against their logits."""
import copy

from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.export import latency_model
from lab.verify import full, logit_parity

val = load_corpus("base").val
TEXTS = [val[i * 40_000: i * 40_000 + 64][None] for i in range(8)]
for name, model in (("BASE", base_model()[0]), ("LATENCY", latency_model())):
    wide = copy.deepcopy(model).double()
    floor = logit_parity(lambda ids, w=wide: full(w)(ids).float(), full(model), TEXTS, 0.0)["max"]
    largest = max(full(model)(ids).abs().max().item() for ids in TEXTS)
    print(f"{name:8} floor {floor:.1e}, largest logit {largest:5.2f}, floor / largest {floor / largest:.1e}")
