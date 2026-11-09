"""The chapter's shards, for the exercises: written to a temporary directory that is removed on exit."""
import contextlib
import tempfile

from lab.corpus import load_text
from lab.data import load_sample
from lab.shards import write_shards

T, SHARD_TOKENS = 32, 8192


@contextlib.contextmanager
def shards():
    """The manifest of s01's 30 shards and the list of its windows, as (shard, offset)."""
    tok, _ = load_sample()
    paragraphs = [p for p in load_text("sample").split("\n\n") if p.strip()]
    docs = [("sample", f"p{i:04d}", p) for i, p in enumerate(paragraphs[: int(0.9 * len(paragraphs))])]
    with tempfile.TemporaryDirectory() as tmp:
        manifest = write_shards(docs, tmp, SHARD_TOKENS, tok)
        yield manifest, [(i, o) for i, s in enumerate(manifest.shards) for o in range(0, s.tokens - T, T)]
