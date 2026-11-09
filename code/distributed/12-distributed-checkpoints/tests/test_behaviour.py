"""What the chapter claims, on small runs: this is what CI checks. No test reads a timing. Ports 29732-29735 only,
one test at a time; every file goes into pytest's tmp_path, which pytest removes."""
import ast
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import sys
import threading
from pathlib import Path

import lab.distckpt as distckpt
import pytest
import torch
from lab.objectstore import LocalObjectStore

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
import kill_points  # noqa: E402


def load(step, **override):
    """A step's definitions and the code before its last definition."""
    tree = ast.parse((HERE / "steps" / step).read_text(encoding="utf8"))
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


def test_every_kill_point_leaves_a_complete_checkpoint():
    results = {point: kill_points.attempt(point) for point in kill_points.POINTS}
    assert all(good for _, good in results.values())
    assert {point for point, (step, _) in results.items() if step == 300} == {(0, "COMMIT", "after")}
    assert {step for step, _ in results.values()} == {200, 300}


def mutant_commit(group, root, step, numel, written, store=None):
    """The marker before the barrier: rank 0 commits without waiting for anyone."""
    store, prefix = distckpt._where(root, store)
    if group.rank == 0:
        n = -(-numel // group.world)
        manifest = (f'{{"step": {step}, "world": {group.world}, "numel": {numel}, "shards": ['
                    + ", ".join(f'{{"key": "shard-{r}", "offset": {r * n}, "length": {n}, "bytes": 0, "sha256": ""}}'
                                for r in range(group.world)) + "]}").encode()
        store.put(distckpt._key(prefix, step, "manifest.json"), manifest)
        store.put_if_absent(distckpt._key(prefix, step, "COMMIT"), hashlib.sha256(manifest).hexdigest().encode())


def test_mutant_marker_before_barrier_is_caught(monkeypatch):
    monkeypatch.setattr(kill_points, "commit", mutant_commit)
    with pytest.raises((ValueError, KeyError)):
        kill_points.attempt((2, "shard-2", "before"))


def test_marker_is_what_counts(tmp_path):
    """A mutant that takes any step with a manifest as complete would pick step 300 here; the real one does not."""
    store = LocalObjectStore(tmp_path)
    store.put("run/step-00000200/manifest.json", b"{}")
    store.put("run/step-00000200/COMMIT", b"x")
    store.put("run/step-00000300/manifest.json", b"{}")
    assert distckpt.latest_complete("run", store=store) == 200
    by_manifest = max(int(k[9:17]) for k in store.list("run/") if k.endswith("manifest.json"))
    assert by_manifest == 300


def test_reshard_round_trip_and_off_by_one_mutant(tmp_path):
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=kill_points.worker, args=(r, str(tmp_path), None)) for r in range(kill_points.WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    store = LocalObjectStore(tmp_path)
    assert distckpt.latest_complete("run", store=store) == 300
    want = kill_points.state_of(300)
    for world in (4, 3, 2, 1):
        parts = [distckpt.load_resharded("run", 300, r, world, store=store) for r in range(world)]
        assert torch.equal(torch.cat([p["tensors"]["weights"] for p in parts])[: kill_points.NUMEL], want)
        assert all(p["extra"] == {"step": 300} for p in parts)
    source = inspect.getsource(distckpt).replace('t[a - entry["offset"] : b', 't[a - entry["offset"] + 1 : b')
    mutant = {}
    exec(compile(source, "distckpt_mutant", "exec"), mutant)
    parts = [mutant["load_resharded"]("run", 300, r, 3, store=store)["tensors"]["weights"] for r in range(3)]
    assert not torch.equal(torch.cat(parts)[: kill_points.NUMEL], want)


def test_checksum_refuses_a_flipped_bit(tmp_path):
    store = LocalObjectStore(tmp_path)
    numel, state = 1_000, torch.arange(1_000, dtype=torch.float32)
    written = distckpt.save_shard("run", 100, 0, {"weights": state}, extra={"step": 100}, store=store)
    manifest = json.dumps({"step": 100, "world": 1, "numel": numel, "shards": [
        {"key": "shard-0", "offset": 0, "length": numel, "bytes": written[0], "sha256": written[1].hex()}]}).encode()
    store.put("run/step-00000100/manifest.json", manifest)
    store.put("run/step-00000100/COMMIT", hashlib.sha256(manifest).hexdigest().encode())
    assert torch.equal(distckpt.load_resharded("run", 100, 0, 1, store=store)["tensors"]["weights"], state)
    data = bytearray(store.get("run/step-00000100/shard-0"))
    data[len(data) // 2] ^= 1
    store.put("run/step-00000100/shard-0", bytes(data))
    with pytest.raises(ValueError, match="not those the manifest recorded"):
        distckpt.load_resharded("run", 100, 0, 1, store=store)
    store.put("run/step-00000100/manifest.json", manifest.replace(b'"world": 1', b'"world": 2'))
    with pytest.raises(ValueError, match="not the one COMMIT names"):
        distckpt.load_resharded("run", 100, 0, 1, store=store)


def test_prune_keeps_the_newest_and_deletes_markers_first(tmp_path, monkeypatch):
    store = LocalObjectStore(tmp_path)
    for step in (100, 200, 300):
        for name in ("shard-0", "manifest.json", "COMMIT"):
            store.put(f"run/step-{step:08d}/{name}", b"x")
    store.put("run/step-00000400/shard-0", b"x")  # a save in progress
    deleted = []
    real = store.delete

    def delete_then_die(key):
        real(key)
        deleted.append(key)
        if len(deleted) == 2:
            raise SystemExit("killed while pruning")

    monkeypatch.setattr(store, "delete", delete_then_die)
    with pytest.raises(SystemExit):
        distckpt.prune("run", keep=1, store=store)
    assert deleted[0].endswith("/COMMIT")
    assert distckpt.complete_steps("run", store=store) == [200, 300]  # step 100 lost its marker first: not complete
    monkeypatch.undo()
    assert distckpt.prune("run", keep=1, store=store) == [100, 200]
    assert distckpt.complete_steps("run", store=store) == [300]
    assert store.list("run/step-00000400/") == ["run/step-00000400/shard-0"]  # newer than the newest kept: untouched


def test_write_behind_needs_a_snapshot(tmp_path):
    space = load("s10_snapshot.py", RATE=1e5)  # the 80 kB of weights take most of a second to write
    for copy, want in ((False, 1.0), (True, 0.0)):
        live = {"weights": torch.zeros(20_000), "step": 1}
        state = space["snapshot"](live) if copy else live
        root = str(tmp_path / str(copy))
        writer = threading.Thread(target=space["write_behind"], args=(root, 0, state, {}))
        writer.start()
        live["weights"] += 1  # the next training step, while the writer works
        writer.join()
        saved = torch.load(os.path.join(space["folder"](root, 1), "shard-0.pt"))
        assert torch.equal(saved["weights"], torch.full((20_000,), want))


def test_mixed_shards_load_silently(tmp_path):
    space = load("s02_mixed.py")
    space["run"](4, 29732, 220, str(tmp_path), kill=(2, 200))
    assert [space["read"](str(tmp_path), r)["step"] for r in range(4)] == [200, 200, 100, 200]
