import hashlib
import tempfile

import numpy as np
from lab.corpus import load_text
from lab.data import load_sample
from lab.shards import read_manifest, write_shards

T, SHARD_TOKENS = 32, 8192
tok, _ = load_sample()
paragraphs = [p for p in load_text("sample").split("\n\n") if p.strip()]
cut = int(0.9 * len(paragraphs))  # the last tenth is held out for validation
docs = [("sample", f"p{i:04d}", p) for i, p in enumerate(paragraphs[:cut])]


def windows_of(manifest):
    """Every window of T + 1 tokens as (shard, offset); a shard's tail shorter than a window is dropped."""
    return [(i, o) for i, s in enumerate(manifest.shards) for o in range(0, s.tokens - T, T)]


def read(manifest, ref):
    """The tokens of one window, read from its shard file."""
    shard, offset = ref
    data = np.memmap(manifest.root / manifest.shards[shard].file, dtype=np.uint16, mode="r")
    return data[offset : offset + T + 1].astype(np.int64)


with tempfile.TemporaryDirectory() as tmp:  # removed, with the shards, when the block ends
    manifest = write_shards(docs, tmp, SHARD_TOKENS, tok)
    refs = windows_of(manifest)
    print(f"{len(manifest.shards)} shards, {sum(s.tokens for s in manifest.shards):,} tokens, {len(refs):,} windows")
    print(f"smallest shard {min(s.tokens for s in manifest.shards):,} tokens; files failing their checksum: "
          f"{read_manifest(tmp).verify()}")
    digest = hashlib.sha256("".join(s.sha256 for s in manifest.shards).encode()).hexdigest()[:12]
    first = read(manifest, refs[0])
    print(f"digest of the shards {digest}; first window starts {tok.decode(first[:12].tolist())!r}")
