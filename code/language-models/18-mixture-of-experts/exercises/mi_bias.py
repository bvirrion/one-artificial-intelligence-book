"""Exercise 8: why shuffled subjects still give I(expert; subject | token) > 0. The plug-in
estimate of mutual information from counts is biased upward; Miller and Madow's first-order
bias for a table with r used rows and c used columns over n samples is (r - 1)(c - 1) / (2 n ln 2)
bits, and the conditional version sums it over the tokens. Second layer of the chapter's model."""
import math
import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moe import MOE, trained  # noqa: E402


def mi(a, b):
    joint = torch.zeros(int(a.max()) + 1, int(b.max()) + 1)
    joint.index_put_((a, b), torch.ones(len(a)), accumulate=True)
    p = joint / joint.sum()
    expected = p.sum(1, keepdim=True) * p.sum(0, keepdim=True)
    kept = p > 0
    return (p[kept] * (p[kept] / expected[kept]).log2()).sum().item()


def bias(e, d, token):
    """Sum over tokens of (experts seen - 1)(subjects seen - 1) / (2 n ln 2)."""
    total = 0.0
    for t in token.unique():
        mask = token == t
        r, c = len(e[mask].unique()), len(d[mask].unique())
        total += (r - 1) * (c - 1)
    return total / (2 * len(e) * math.log(2))


def main():
    corpus, model = load_corpus(), trained(1, **MOE)
    spans = [s for s in corpus.domains if s.split == "val"]
    names = sorted({s.domain for s in spans})
    n = (len(corpus.val) - 1) // 64 * 64
    domain, doc = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
    for i, s in enumerate(spans):
        domain[s.start : min(s.end, n)] = names.index(s.domain)
        doc[s.start : min(s.end, n)] = i
    picks = []
    model.blocks[1].feed_forward.register_forward_pre_hook(
        lambda m, inp: picks.append(m.router(inp[0]).argmax(-1).flatten()))
    with torch.no_grad():
        for chunk in corpus.val[:n].view(-1, 64).split(64):
            model(chunk)
    e, token = torch.cat(picks), corpus.val[:n]
    fake = torch.randperm(len(spans), generator=torch.Generator().manual_seed(0))
    shuffled = torch.tensor([names.index(spans[j].domain) for j in fake])[doc]
    print(f"{n:,} tokens in {len(spans)} documents, {len(token.unique())} distinct tokens")
    for label, d in (("subjects", domain), ("shuffled subjects", shuffled)):
        given = mi(e, d * 528 + token) - mi(e, token)
        print(f"{label:18s} plug-in I(expert; subject | token) {given:.4f} bits,"
              f" Miller-Madow bias {bias(e, d, token):.4f}")


if __name__ == "__main__":
    main()
