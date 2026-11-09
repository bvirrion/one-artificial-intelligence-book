import torch
from lab.chat import load_tokenizer
from lab.corpus import load_documents, load_text

tok = load_tokenizer()
docs = [(domain, doc_id, text) for domain, doc_id, text in load_documents("base", "train")]
code = [p.strip() for p in load_text("code").split("\n\n\n")]
docs += [("code", f"code-{i}", p) for i, p in enumerate(code[:280])]
ids, sizes = [], {}
for domain, _, text in docs:
    piece = tok.encode(text + "\n\n")
    ids += piece
    sizes[domain] = sizes.get(domain, 0) + len(piece)
data = torch.tensor(ids)
print(f"{len(docs)} documents, {len(data):,} tokens; by domain:", sizes)
print(f"in memory as int64: {data.nbytes / 2**20:.1f} MiB; as uint16 it would be {len(data) * 2 / 2**20:.1f} MiB")
for tokens in (1e9, 1e12, 15e12):
    gib = tokens / 2**30
    print(f"{tokens:>18,.0f} tokens: {8 * gib:>10,.0f} GiB as int64, {2 * gib:>9,.0f} GiB as uint16")
starts = torch.randint(len(data) - 65, (4,), generator=torch.Generator().manual_seed(0))
print("four random windows start at", starts.tolist(), "of", f"{len(data):,}")
