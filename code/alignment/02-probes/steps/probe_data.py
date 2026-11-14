"""The data of ch. 2's probes: four windows of 129 tokens from each validation document of the
base corpus, the labels of four properties at 32 positions per window, and the activations."""
import torch
from lab.corpus import load_corpus
from lab.interp import run_with_cache

POSITIONS = torch.arange(64, 128, 2)  # every other position with at least 64 tokens before it
SITES = ["embed", "resid.0", "resid.1", "resid.2", "resid.3"]


def windows(seed=1):
    corpus = load_corpus("base")
    names = sorted({s.domain for s in corpus.domains})
    piece = [corpus.tok.decode([i]) for i in range(512)]  # the 512 text tokens
    g = torch.Generator().manual_seed(seed)
    ids, domain, doc, inside = [], [], [], []
    spans = [s for s in corpus.domains if s.split == "val" and s.end - s.start > 129]
    for d, span in enumerate(spans):
        text = corpus.val[span.start:span.end]
        dollars = torch.tensor([piece[t].count("$") if t < 512 else 0 for t in text.tolist()])
        parity = dollars.cumsum(0) % 2  # 1 after an odd number of $: inside a formula
        for _ in range(4):
            a = torch.randint(0, len(text) - 129, (1,), generator=g).item()
            ids.append(text[a:a + 129])
            inside.append(parity[a:a + 129])
            domain.append(names.index(span.domain))
            doc.append(d)
    return {"ids": torch.stack(ids), "domain": torch.tensor(domain), "doc": torch.tensor(doc),
            "inside": torch.stack(inside), "names": names, "piece": piece}


def labels(w, prop):
    """One label per row: a window's position in POSITIONS, window by window."""
    rows = len(POSITIONS)
    if prop == "domain":
        return w["domain"].repeat_interleave(rows)
    if prop == "in formula":
        return w["inside"][:, POSITIONS].reshape(-1)
    digit = prop == "next is a digit"  # otherwise "word start"
    tokens = w["ids"][:, POSITIONS + 1] if digit else w["ids"][:, POSITIONS]
    test = str.isdigit if digit else (lambda c: c == " ")
    first = [w["piece"][t][:1] if t < 512 else "" for t in tokens.reshape(-1).tolist()]
    return torch.tensor([test(c) if c else False for c in first]).long()


def features(model, w, sites=SITES, batch=64):
    """{site: (rows, d)} at POSITIONS, in the order of labels()."""
    out = {s: [] for s in sites}
    for i in range(0, len(w["ids"]), batch):
        _, cache = run_with_cache(model, w["ids"][i:i + batch, :128], sites)
        for s in sites:
            out[s].append(cache[s][:, POSITIONS])
    return {s: torch.cat(v).flatten(0, 1) for s, v in out.items()}


def doc_split(w, seed=2):
    """A test mask over rows: every row of a third of the documents, drawn at random."""
    docs = w["doc"].unique()
    order = torch.randperm(len(docs), generator=torch.Generator().manual_seed(seed))
    test = docs[order][: len(docs) // 3]
    return torch.isin(w["doc"], test).repeat_interleave(len(POSITIONS))


def balanced(y, mask, seed=3):
    """Row indices within mask with as many of each class as the rarest class has."""
    g = torch.Generator().manual_seed(seed)
    idx = [torch.nonzero(mask & (y == k)).flatten() for k in y.unique()]
    n = min(len(i) for i in idx)
    return torch.cat([i[torch.randperm(len(i), generator=g)[:n]] for i in idx])
