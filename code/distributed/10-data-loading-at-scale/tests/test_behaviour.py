"""What the chapter claims, on small runs: this is what CI checks. No test here reads a timing. No test opens a port."""
import ast
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from lab.shards import write_shards

HERE = Path(__file__).resolve().parents[1]


def load(step, replace=None, **override):
    """A step's definitions and the code before its last definition; `replace` edits the source (a mutant)."""
    source = (HERE / "steps" / step).read_text(encoding="utf8")
    for old, new in (replace or {}).items():
        assert old in source
        source = source.replace(old, new)
    tree = ast.parse(source)
    last = max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef | ast.ClassDef))
    tree.body = tree.body[: last + 1]
    space = {"__name__": step}
    exec(compile(tree, step, "exec"), space)
    space.update(override)
    return space


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    """The chapter's shards, in a directory pytest removes, and their windows in s06's shuffled order."""
    space = load("s06_split.py")
    manifest = write_shards(space["docs"], tmp_path_factory.mktemp("shards"), space["SHARD_TOKENS"], space["tok"])
    refs = space["windows_of"](manifest)
    order = [refs[i] for i in space["np"].random.default_rng(0).permutation(len(refs))]
    return manifest, order


def read_all(space, manifest, order, world, workers):
    """Every window index each (rank, loader process) yields, the processes played in turn in this process."""
    counts = Counter()
    for rank in range(world):
        for worker in range(workers):
            space["get_worker_info"] = lambda w=worker: SimpleNamespace(num_workers=workers, id=w)
            counts.update(i for i, _ in space["Stream"](manifest, order, rank, world))
    return counts


@pytest.mark.parametrize(("world", "workers"), [(1, 1), (1, 3), (2, 2), (4, 3), (3, 5)])
def test_every_window_exactly_once_for_ranks_times_processes(shards, world, workers):
    manifest, order = shards
    counts = read_all(load("s06_split.py"), manifest, order, world, workers)
    assert len(counts) == len(order) and set(counts.values()) == {1}


def test_mutant_that_ignores_the_rank_reads_every_window_once_per_rank(shards):
    manifest, order = shards
    mutant = load("s06_split.py", {"self.rank * workers + worker, self.world * workers": "worker, workers"})
    counts = read_all(mutant, manifest, order, 4, 3)
    assert set(counts.values()) == {4}


def test_stream_without_a_split_gives_each_process_everything(shards):
    manifest, order = shards
    space = load("s05_dup.py")
    space["get_worker_info"] = lambda: SimpleNamespace(num_workers=3, id=0)
    assert [i for i, _ in space["Stream"](manifest, order[:50])] == list(range(50))


def test_real_loader_processes_split_the_same_way(shards):
    manifest, order = shards
    space = load("s06_split.py")
    counts = Counter()
    for rank in range(2):
        loader = space["DataLoader"](space["Stream"](manifest, order, rank, 2), batch_size=8, num_workers=2)
        counts.update(j for i, _ in loader for j in i.tolist())
    assert len(counts) == len(order) and set(counts.values()) == {1}


def test_endless_stream_gives_each_window_once_per_epoch(shards):
    manifest, order = shards
    space = load("s08_wrap.py")
    stream = iter(space["Stream"](manifest, order, 1, 4))
    ids = [next(stream)[0] for _ in range(3000)]
    mine = {i for i, ref in enumerate(order) if ref[0] % 4 == 1}
    assert set(ids) == mine
    k = len(mine)
    assert all(len(set(ids[e : e + k])) == len(ids[e : e + k]) for e in range(0, len(ids), k))


def test_resume_needs_each_process_count(shards):
    manifest, order = shards
    space = load("s12_resume.py")
    full = {j for ids in space["batches"](manifest, order, 0) for j in ids}
    before = space["batches"](manifest, order, 0, stop=20)
    own = Counter()
    for b, ids in enumerate(before):
        own[b % space["WORKERS"]] += len(ids)
    for skip, missing in ((dict(own), 0), (dict.fromkeys(range(3), 8 * 20), None)):
        seen = Counter(j for ids in before + space["batches"](manifest, order, 0, skip) for j in ids)
        assert max(seen.values()) == 1
        if missing == 0:
            assert set(seen) == full
        else:
            assert len(full - set(seen)) == 2 * 8 * 20


@pytest.mark.parametrize("fraction", [0.3, 0.5, 0.9])
def test_lru_on_a_cyclic_scan_hits_nothing_below_full_size(fraction):
    space = load("s11_cache.py", ITEMS=600)
    size = int(fraction * 600)
    assert space["hit_rate"](space["LRU"](size), False) == 0
    shuffled = space["hit_rate"](space["LRU"](size), True)
    assert 0 < shuffled < fraction
    for shuffled in (False, True):
        assert abs(space["hit_rate"](space["Pinned"](size), shuffled) - size / 600) < 1e-12
    assert space["hit_rate"](space["LRU"](600), False) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
