"""Sharded checkpoints with a manifest and a commit marker, on an object store, as built in Book 8 ch. 12.

Every rank writes its own shard of a step; once all have, rank 0 writes the manifest (step, world, global length,
each shard's offset, length, size and SHA-256), then a COMMIT object holding the manifest's SHA-256, created with
put_if_absent. A checkpoint exists if and only if its COMMIT does. Nothing is renamed, so the same code runs on an
object store and, through lab.objectstore.LocalObjectStore, on a local directory. Readers verify every byte they use,
and can load a checkpoint written by any number of ranks on any other number (resharding). Sharded tensors are flat:
rank r of `world` holds elements [r n, (r + 1) n) of a vector of `numel` elements padded to world n.
"""
import hashlib
import io
import json

import torch
import torch.nn.functional as F

from lab.collectives import all_gather
from lab.objectstore import LocalObjectStore


def _where(root, store):
    """The store and the key prefix: `root` is a directory if no store is given, else a prefix in the store."""
    if store is None:
        return LocalObjectStore(root), ""
    return store, root.rstrip("/") + "/"


def _key(prefix, step, name):
    return f"{prefix}step-{step:08d}/{name}"


def save_shard(root, step, rank, tensors, extra=None, store=None):
    """Write this rank's flat tensors, and `extra`, the state every rank holds the same; the size and SHA-256 digest."""
    store, prefix = _where(root, store)
    buffer = io.BytesIO()
    torch.save({"tensors": tensors, "extra": extra}, buffer)
    data = buffer.getvalue()
    store.put(_key(prefix, step, f"shard-{rank}"), data)
    return len(data), hashlib.sha256(data).digest()


def commit(group, root, step, numel, written, store=None):
    """Called by every rank after save_shard; rank 0 publishes the checkpoint. True on the rank that created COMMIT."""
    store, prefix = _where(root, store)
    size, sha = written
    sizes = all_gather(group, torch.tensor([size]))  # every rank has written once this returns: also a barrier
    sums = all_gather(group, torch.frombuffer(bytearray(sha), dtype=torch.uint8))
    if group.rank != 0:
        return False
    n = -(-numel // group.world)
    manifest = json.dumps({"step": step, "world": group.world, "numel": numel, "shards": [
        {"key": f"shard-{r}", "offset": r * n, "length": n, "bytes": sizes[r].item(),
         "sha256": sums[32 * r : 32 * r + 32].numpy().tobytes().hex()} for r in range(group.world)]}).encode()
    store.put(_key(prefix, step, "manifest.json"), manifest)
    return store.put_if_absent(_key(prefix, step, "COMMIT"), hashlib.sha256(manifest).hexdigest().encode())


def complete_steps(root, store=None):
    """Every step that has a COMMIT, oldest first."""
    store, prefix = _where(root, store)
    keys = store.list(prefix + "step-")
    return sorted(int(k[len(prefix) + 5 : len(prefix) + 13]) for k in keys if k.endswith("/COMMIT"))


def latest_complete(root, store=None):
    """The newest committed step, or None."""
    steps = complete_steps(root, store)
    return steps[-1] if steps else None


def _manifest(store, prefix, step):
    manifest = store.get(_key(prefix, step, "manifest.json"))
    if hashlib.sha256(manifest).hexdigest().encode() != store.get(_key(prefix, step, "COMMIT")):
        raise ValueError(f"step {step}: the manifest is not the one COMMIT names")
    return json.loads(manifest)


def _shard(store, prefix, step, entry):
    data = store.get(_key(prefix, step, entry["key"]))
    if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"step {step}, {entry['key']}: the bytes are not those the manifest recorded")
    return torch.load(io.BytesIO(data))


def load_resharded(root, step, rank, world, store=None):
    """Rank `rank` of `world`'s slice of every sharded tensor, and the shared state: {'tensors': ..., 'extra': ...}."""
    store, prefix = _where(root, store)
    manifest = _manifest(store, prefix, step)
    numel, n = manifest["numel"], -(-manifest["numel"] // world)
    lo, hi = rank * n, (rank + 1) * n
    cuts, extra = {}, None
    for entry in manifest["shards"]:
        a, b = max(lo, entry["offset"]), min(hi, entry["offset"] + entry["length"], numel)
        if a < b:
            old = _shard(store, prefix, step, entry)
            extra = old["extra"] if extra is None else extra
            for name, t in old["tensors"].items():
                cuts.setdefault(name, []).append(t[a - entry["offset"] : b - entry["offset"]])
    tensors = {name: F.pad(torch.cat(c), (0, n - sum(x.numel() for x in c))) for name, c in cuts.items()}
    return {"tensors": tensors, "extra": extra}


def prune(root, keep=2, store=None):
    """Delete all but the newest `keep` committed checkpoints, and anything older than the oldest kept.

    Call it only after the newest checkpoint is committed. A checkpoint loses its COMMIT before anything else, so a
    pruning interrupted half-way never leaves an incomplete checkpoint that looks complete."""
    assert keep >= 1, "keep at least the newest checkpoint"
    steps = complete_steps(root, store)  # before _where: given the resolved store, root would be read as a prefix
    store, prefix = _where(root, store)
    if len(steps) <= keep:
        return []
    every = sorted({int(k[len(prefix) + 5 : len(prefix) + 13]) for k in store.list(prefix + "step-")})
    doomed = [s for s in every if s < steps[-keep]]
    for step in doomed:
        store.delete(_key(prefix, step, "COMMIT"))
        for key in store.list(_key(prefix, step, "")):
            store.delete(key)
    return doomed
