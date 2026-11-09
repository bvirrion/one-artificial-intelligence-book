import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from moe import MOE, trained  # noqa: E402


def mi(a, b):
    """Mutual information in bits between two label sequences, from their counts."""
    joint = torch.zeros(int(a.max()) + 1, int(b.max()) + 1)
    joint.index_put_((a, b), torch.ones(len(a)), accumulate=True)
    p = joint / joint.sum()
    expected = p.sum(1, keepdim=True) * p.sum(0, keepdim=True)
    kept = p > 0
    return (p[kept] * (p[kept] / expected[kept]).log2()).sum().item()


corpus, model = load_corpus(), trained(1, **MOE)
spans = [s for s in corpus.domains if s.split == "val"]
names = sorted({s.domain for s in spans})
n = (len(corpus.val) - 1) // 64 * 64
domain, doc = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
for i, s in enumerate(spans):
    domain[s.start : min(s.end, n)] = names.index(s.domain)
    doc[s.start : min(s.end, n)] = i
picks = [[] for _ in model.blocks]
for layer, block in enumerate(model.blocks):
    def keep(m, inp, layer=layer):  # the router's first choice for every token
        picks[layer].append(m.router(inp[0]).argmax(-1).flatten())

    block.feed_forward.register_forward_pre_hook(keep)
with torch.no_grad():
    for chunk in corpus.val[:n].view(-1, 64).split(64):
        model(chunk)
token = corpus.val[:n]
fake = torch.randperm(len(spans), generator=torch.Generator().manual_seed(0))
shuffled = torch.tensor([names.index(spans[j].domain) for j in fake])[doc]
print(f"{n:,} validation tokens, {len(names)} domains: {', '.join(names)}")
print("layer  H(expert)  I(expert; domain)  I(expert; token)  I(expert; domain | token)")
for layer, chosen in enumerate(picks):
    e = torch.cat(chosen)
    given = mi(e, domain * 528 + token) - mi(e, token)
    fake_given = mi(e, shuffled * 528 + token) - mi(e, token)
    print(f"{layer + 1:5d}  {mi(e, e):9.2f}  {mi(e, domain):17.3f}  {mi(e, token):16.2f}"
          f"  {given:10.3f} (documents shuffled {fake_given:.3f})")
e = torch.cat(picks[1])
overall, tops = torch.bincount(e, minlength=16) / len(e), {}
for k, name in enumerate(names):
    share = torch.bincount(e[domain == k], minlength=16) / (domain == k).sum()
    top = tops[name] = int((share / overall).argmax())
    print(f"layer 2, {name:9s}: expert {top:2d} takes {share[top]:.1%} of its tokens"
          f" against {overall[top]:.1%} overall")
math = tops["math"]
common = torch.bincount(token[e == math], minlength=528).argsort(descending=True)[:6]
sent = [((e == math) & (token == t)).sum() / (token == t).sum() for t in common]
text = [corpus.tok.decode([int(t)]) for t in common]
pieces = [f"{piece!r} {v:.0%}" for piece, v in zip(text, sent, strict=True)]
print(f"expert {math}'s commonest tokens, and the share of each sent to it:")
print("  " + ", ".join(pieces))
