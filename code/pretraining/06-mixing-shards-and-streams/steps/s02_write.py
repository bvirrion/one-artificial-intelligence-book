import hashlib
import json
from collections import Counter

import numpy as np
from lab.chat import load_tokenizer
from lab.corpus import load_documents, load_text
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-06" / "shards"
TOKENS_PER_SHARD = 32_768  # 64 KB of uint16 per file
tok = load_tokenizer()


def write_shards(docs, root, tokens_per_shard):
    """Documents to files of tokens_per_shard uint16 ids, one domain per file, and a manifest of the files."""
    root.mkdir(parents=True, exist_ok=True)
    shards, pending = [], {}

    def flush(domain, ids, starts):
        name = f"{domain}-{sum(s['domain'] == domain for s in shards):05d}.bin"
        data = np.asarray(ids, dtype=np.uint16).tobytes()
        (root / name).write_bytes(data)
        shards.append({"file": name, "domain": domain, "tokens": len(ids), "documents": starts,
                       "sha256": hashlib.sha256(data).hexdigest()})

    for domain, _, text in docs:
        ids, starts = pending.get(domain, ([], 0))
        ids, starts = ids + tok.encode(text + "\n\n"), starts + 1
        while len(ids) >= tokens_per_shard:  # a document may run on into the next shard
            flush(domain, ids[:tokens_per_shard], starts)
            ids, starts = ids[tokens_per_shard:], 0
        pending[domain] = (ids, starts)
    for domain, (ids, starts) in pending.items():
        if ids:
            flush(domain, ids, starts)
    (root / "manifest.json").write_text(json.dumps({"dtype": "uint16", "shards": shards}, indent=1))
    return shards


docs = list(load_documents("base", "train"))
code = [p.strip() for p in load_text("code").split("\n\n\n")]
docs += [("code", f"code-{i}", p) for i, p in enumerate(code[:280])]
shards = write_shards(docs, OUT, TOKENS_PER_SHARD)
print(f"vocabulary {tok.vocab_size}: ids need 2 bytes; {len(shards)} shards, shards per domain:",
      dict(Counter(s["domain"] for s in shards)))
print(f"{sum(s['tokens'] for s in shards):,} tokens, {sum((OUT / s['file']).stat().st_size for s in shards):,} bytes")
print("the first entry of the manifest:", json.dumps(shards[0])[:110])
print("the last code shard:", {k: shards[-1][k] for k in ("file", "tokens", "documents")})
