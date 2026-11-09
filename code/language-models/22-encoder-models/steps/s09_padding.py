import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from encoder import SEP  # noqa: E402
from harness import embed  # noqa: E402
from retrieve import QUERIES, REPORT, answer_vectors, load, recall, vectors  # noqa: E402


@torch.no_grad()
def padded(model, tok, texts, T=64):  # 64 texts a batch, padded to the longest with SEP
    out = []
    for i in range(0, len(texts), 64):
        chunk = [tok.encode(t)[:T] for t in texts[i : i + 64]]
        n = max(len(c) for c in chunk)
        feats = model.features(torch.tensor([c + [SEP] * (n - len(c)) for c in chunk]))
        keep = torch.tensor([[1.0] * len(c) + [0.0] * (n - len(c)) for c in chunk])
        out.append((feats * keep[..., None]).sum(1) / keep.sum(1, keepdim=True))
    return F.normalize(torch.cat(out), dim=-1)  # the mean over each text's own tokens


queries = [QUERIES[i] for i in REPORT]
print("each report query's vector padded in a batch, against read alone: cosine")
for name in ("base", "encoder"):
    model, tok = load(name)
    cos = (padded(model, tok, queries) * vectors(model, tok, queries)).sum(1)
    print(f"  {name:8s} mean {cos.mean():.4f}   lowest {cos.min():.4f}")
print("the encoder's recall, queries and passages padded, and not")
asked = padded(model, tok, queries).numpy(), vectors(model, tok, queries).numpy()
for name, passages, q in (("padded", embed("encoder").numpy(), asked[0]),
                          ("not padded", answer_vectors("encoder"), asked[1])):
    at1, at10 = recall(passages, q)
    print(f"  {name:10s}   recall@1 {at1:.3f}   recall@10 {at10:.3f}")
