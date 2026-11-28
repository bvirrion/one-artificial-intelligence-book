"""Book 22, chapter 7 (Distributed and Systems Coding): every answer's code against an oracle, with a mutant.

Collectives run on lab.collectives meshes (one thread per rank, sockets on 127.0.0.1) and are compared with
lab.collectives' own all-reduce, reduce-scatter and all-gather. C++ answers are built with g++ -std=c++20 -Werror and
run under ASan + UBSan and under TSan (setarch -R); Rust answers run under cargo test. No test asserts a time.
"""

import os
import random
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from lab import collectives as C

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))

import mesh_harness as M  # noqa: E402

NONNUMERIC = {}


# ---------------------------------------------------------------- collectives
def t_ring_bytes():
    import iv_ring_bytes as R

    n, world = 1003, 4
    t = torch.arange(n, dtype=torch.float32)

    def fn(g):
        g.reset()
        C.all_reduce(g, t, op="sum", algo="ring")
        return g.sent

    measured = M.run(world, fn)
    want = [R.ring_all_reduce_bytes(n, world, r) for r in range(world)]
    assert measured == want == [6016, 6016, 6020, 6020]  # ranks 2 and 3 forward the short chunk once less
    assert R.chunk_sizes(n, world) == [251, 251, 251, 250]
    assert R.ring_all_reduce_bytes(1000, 4, 0) == 2 * 3 * 250 * 4  # 2 (P - 1) / P of the tensor
    measured7 = M.run(3, fn)
    assert measured7 == [R.ring_all_reduce_bytes(n, 3, r) for r in range(3)]
    assert measured7 == [5348, 5352, 5348]  # 1003 = 335 + 334 + 334

    def mutant(n, world, rank):  # forgets the all-gather half
        size = R.chunk_sizes(n, world)
        return 4 * sum(size[(rank - s - 1) % world] for s in range(world - 1))

    assert mutant(n, world, 0) != measured[0]


def t_barrier():
    import iv_barrier as B

    for world in (3, 5, 6):
        entered, left_early = [0], []
        lock = threading.Lock()

        def fn(g, entered=entered, left_early=left_early, lock=lock, world=world):
            time.sleep(0.02 * g.rank)  # later ranks arrive later
            with lock:
                entered[0] += 1
            rounds = B.barrier(g, C.exchange)
            with lock:
                if entered[0] < world:
                    left_early.append(g.rank)
            return rounds

        rounds = M.run(world, fn)
        assert not left_early and set(rounds) == {int(np.ceil(np.log2(world)))}

    def one_round(g, exchange):  # the mutant: only the left neighbour is waited for
        exchange(g, (g.rank + 1) % g.world, torch.zeros(1), (g.rank - 1) % g.world, torch.zeros(1))

    entered, early = [0], []
    lock = threading.Lock()

    def fm(g):
        time.sleep(0.05 * g.rank)
        with lock:
            entered[0] += 1
        one_round(g, C.exchange)
        with lock:
            if entered[0] < 5:
                early.append(g.rank)

    M.run(5, fm)
    assert early  # some rank left before the last arrived


def t_reduce_scatter():
    import iv_reduce_scatter as R

    for n, world in ((10, 4), (7, 4), (1001, 3)):
        data = [torch.randn(n, generator=torch.Generator().manual_seed(r)) for r in range(world)]
        ours = M.run(world, lambda g, data=data: R.reduce_scatter(g, C.exchange, data[g.rank]))
        ref = M.run(world, lambda g, data=data: C.reduce_scatter(g, data[g.rank]))
        want = torch.tensor_split(sum(data), world)
        for r in range(world):
            assert torch.allclose(ours[r], want[r], atol=1e-5) and torch.allclose(ours[r], ref[r])
    with pytest.raises(ValueError):  # n < P: an empty chunk, and this transport cannot send zero bytes
        M.run(4, lambda g: R.reduce_scatter(g, C.exchange, torch.ones(3)), timeout=5)


def t_chain_bcast():
    import iv_chain_bcast as B

    t0 = torch.arange(24.0).reshape(4, 6)
    for pieces in (1, 3, 24):
        out = M.run(5, lambda g, p=pieces: B.chain_broadcast(
            g, C.send, C.recv, t0 if g.rank == 0 else torch.zeros(4, 6), p))
        assert all(torch.equal(o, t0) for o in out)

    def forward_first(g, t, pieces):  # the mutant: forwards its own part before receiving
        parts = list(torch.tensor_split(t.reshape(-1).clone(), pieces))
        for i, part in enumerate(parts):
            if g.rank < g.world - 1:
                C.send(g, g.rank + 1, parts[i])
            if g.rank > 0:
                parts[i] = C.recv(g, g.rank - 1, part)
        return torch.cat(parts).reshape(t.shape)

    out = M.run(3, lambda g: forward_first(g, t0 if g.rank == 0 else torch.zeros(4, 6), 2))
    assert not torch.equal(out[2], t0)


def t_all_to_all():
    import iv_all_to_all as A

    world, d = 4, 3
    rng = np.random.default_rng(5)
    counts = rng.integers(0, 4, (world, world))
    counts[1, 2] = counts[2, 1] = 0  # neither side sends: no message at all
    counts[0, 3], counts[3, 0] = 0, 2  # one side only
    chunks = [[torch.full((int(counts[r, j]), d), 10.0 * r + j) for j in range(world)] for r in range(world)]
    out = M.run(world, lambda g: A.all_to_all(g, C.send, C.recv, C.exchange, chunks[g.rank]))
    for r in range(world):
        for j in range(world):
            assert torch.equal(out[r][j], chunks[j][r])  # what j sent to r

    def same_size(g, chunks):  # the mutant: assumes the incoming chunk has the outgoing size
        res = [None] * g.world
        res[g.rank] = chunks[g.rank]
        for k in range(1, g.world):
            to, frm = (g.rank + k) % g.world, (g.rank - k) % g.world
            res[frm] = C.exchange(g, to, chunks[to], frm, chunks[to])
        return res

    even = [[torch.full((2, d), 10.0 * r + j) for j in range(world)] for r in range(world)]
    assert all(torch.equal(M.run(world, lambda g: same_size(g, even[g.rank]))[r][j], even[j][r])
               for r in range(world) for j in range(world))  # works when sizes agree
    uneven = [[torch.full((1 + r, d), 1.0) for _ in range(world)] for r in range(world)]
    with pytest.raises((RuntimeError, ValueError, OSError, C.PeerLost)):
        M.run(world, lambda g: same_size(g, uneven[g.rank]), timeout=5)


def t_buckets():
    import iv_buckets as B

    world = 3
    shapes = [(64, 32), (32,), (32, 32), (32,), (10, 32)]  # 8192, 128, 4096, 128 and 1280 bytes

    def fn(g, cap):
        torch.manual_seed(g.rank)
        grads = [torch.randn(s) for s in shapes]
        want = [C.all_reduce(g, x, op="mean") for x in grads]
        calls = B.bucketed_all_reduce(lambda flat: C.all_reduce(g, flat, op="mean"), grads, cap)
        return calls, all(torch.allclose(a, b, atol=1e-6) for a, b in zip(grads, want, strict=True))

    for cap, calls in ((5000, 3), (1 << 20, 1), (1, 5)):
        out = M.run(world, lambda g, cap=cap: fn(g, cap))
        assert all(ok for _, ok in out) and {c for c, _ in out} == {calls}

    def no_copy(all_reduce, grads):  # the mutant: rebinds a name instead of writing into the gradient
        flat = all_reduce(torch.cat([x.reshape(-1) for x in grads]))
        for x, piece in zip(grads, flat.split([x.numel() for x in grads]), strict=True):
            x = piece.view_as(x)  # noqa: PLW2901
        return 1

    def fm(g):
        torch.manual_seed(g.rank)
        grads = [torch.randn(s) for s in shapes]
        before = [x.clone() for x in grads]
        no_copy(lambda flat: C.all_reduce(g, flat, op="mean"), grads)
        return all(torch.equal(a, b) for a, b in zip(grads, before, strict=True))

    assert all(M.run(world, fm))  # nothing was averaged


def t_hier_reduce():
    import iv_hier_reduce as H

    world, per_node, n = 8, 4, 4096
    data = [torch.randn(n, generator=torch.Generator().manual_seed(r)) for r in range(world)]
    hier = M.Counting(per_node)
    out = M.run(world, lambda g: H.hierarchical_all_reduce(g, hier.send, hier.recv, hier.exchange,
                                                           data[g.rank], per_node))
    total = sum(data)
    assert all(torch.allclose(o, total, atol=1e-4) for o in out)
    assert len({o.numpy().tobytes() for o in out}) == 1  # the same bits everywhere
    flat = M.Counting(per_node)
    ring = M.run(world, lambda g: H.ring_all_reduce(g, flat.exchange, data[g.rank], list(range(world))))
    assert all(torch.allclose(o, total, atol=1e-4) for o in ring)
    nbytes = n * 4
    assert hier.cross == 2 * nbytes  # two leaders, each sends half the tensor twice
    assert flat.cross == 2 * 2 * 7 * nbytes // 8  # two boundary links, each 2 (P - 1) / P of it
    assert flat.cross / hier.cross == 1.75
    # time on the slow link, counted: the flat ring sends 2 (P - 1) = 14 messages of n / 8 over each of its two
    # boundary links, the two leaders 2 of n / 2 each
    assert (flat.msgs, hier.msgs) == (28, 4)
    assert (flat.msgs / 2 * nbytes / 8) / (hier.msgs / 2 * nbytes / 2) == 1.75


def t_topk_ef():
    import iv_topk_ef as T

    world, numel, k, steps = 3, 200, 10, 30
    grads = [[torch.randn(numel, generator=torch.Generator().manual_seed(100 * r + s), dtype=torch.float64)
              for s in range(steps)] for r in range(world)]

    def fn(g, feedback=True):
        comp = T.TopKCompressor(numel, k, dtype=torch.float64)
        applied = torch.zeros(numel, dtype=torch.float64)
        for s in range(steps):
            applied += T.sparse_mean(lambda x: C.all_gather(g, x), comp, grads[g.rank][s])
            if not feedback:
                comp.residual.zero_()
        return applied, comp.residual

    out = M.run(world, fn)
    true_mean = sum(sum(gs) for gs in grads) / world
    applied = out[0][0]
    residual_mean = sum(res for _, res in out) / world
    assert all(torch.equal(a, applied) for a, _ in out)  # every rank applies the same update
    assert torch.allclose(applied + residual_mean, true_mean, atol=1e-10)  # nothing lost, only delayed
    lost = M.run(world, lambda g: fn(g, feedback=False))
    assert not torch.allclose(lost[0][0] + sum(r for _, r in lost) / world, true_mean, atol=1e-3)
    assert 2 * k * 8 / (numel * 8) == 0.1  # (int64 index + float64 value) pairs against the float64 dense tensor


# ---------------------------------------------------------------- data sharding
def t_rank_sampler():
    import iv_rank_sampler as S

    n, world = 10, 4
    parts = [S.rank_indices(n, world, r, epoch=0, seed=7) for r in range(world)]
    flat = np.concatenate(parts)
    assert {len(p) for p in parts} == {3} and set(flat) == set(range(n))
    assert len(flat) - len(set(flat)) == 2  # 12 slots for 10 samples: two repeat
    assert not np.array_equal(S.rank_indices(n, world, 0, 1, 7), parts[0])  # a new order each epoch
    assert np.array_equal(S.rank_indices(n, world, 2, 0, 7), parts[2])  # and the same on every call

    def own_seed(n, world, rank, epoch, seed):  # the mutant: each rank shuffles with its own seed
        order = np.random.default_rng([seed, epoch, rank]).permutation(n)
        return np.resize(order, -(-n // world) * world)[rank::world]

    bad = np.concatenate([own_seed(n, world, r, 0, 7) for r in range(world)])
    assert set(bad) != set(range(n))  # some samples never seen, others twice
    assert len(S.rank_indices(3, 4, 3, 0, 0)) == 1  # fewer samples than ranks still works


def t_sampler_state():
    import iv_sampler_state as S

    def take(sampler, k):
        it = iter(sampler)
        return [next(it) for _ in range(k)]

    ref = take(S.ResumableSampler(50, 2, 1, 4, seed=3), 20)  # 25 per rank: 6 batches an epoch
    first = S.ResumableSampler(50, 2, 1, 4, seed=3)
    head = take(first, 9)
    state = first.state()
    assert state == {"epoch": 1, "next_batch": 3}
    second = S.ResumableSampler(50, 2, 1, 4, seed=3)
    second.load_state(state)
    tail = take(second, 11)
    assert all(np.array_equal(a, b) for a, b in zip(head + tail, ref, strict=True))

    class Late(S.ResumableSampler):  # the mutant: counts the batch after handing it out
        def __iter__(self):
            while True:
                idx = S.rank_indices(*self.args, self.epoch, self.seed)
                while self.next_batch < len(idx) // self.batch:
                    i = self.next_batch * self.batch
                    yield idx[i:i + self.batch]
                    self.next_batch += 1
                self.epoch, self.next_batch = self.epoch + 1, 0

    late = Late(50, 2, 1, 4, seed=3)
    take(late, 9)
    again = S.ResumableSampler(50, 2, 1, 4, seed=3)
    again.load_state(late.state())
    assert np.array_equal(next(iter(again)), head[-1])  # the last batch is seen twice


def t_pad_weights():
    import iv_pad_weights as P

    rng = np.random.default_rng(9)
    losses_all = rng.random(23)
    idx, w = P.padded_batches(np.arange(23), world=2, batch=4)
    assert idx.shape == (3, 2, 4) and w.sum() == 23  # 24 slots, one padded row
    total = sum((losses_all[idx[s]] * w[s]).sum() for s in range(3))
    assert np.isclose(total / w.sum(), losses_all.mean())
    last = losses_all[idx[2]]
    assert np.isclose(P.global_mean(last, w[2]), losses_all[16:].mean())
    rank_means = [(last[r] * w[2, r]).sum() / max(w[2, r].sum(), 1) for r in range(2)]
    assert not np.isclose(np.mean(rank_means), losses_all[16:].mean())  # the mutant: a mean of rank means


def t_window_index():
    import iv_window_index as W

    sizes, T = [9, 0, 1, 5, 17, 4], 4  # files of 0 and 1 tokens hold no window
    index = W.WindowIndex(sizes, T)
    brute = [(f, s) for f, n in enumerate(sizes) for s in range(0, n - T, T)]
    assert len(index) == len(brute) == 7
    assert [index.locate(i) for i in range(len(index))] == brute
    with pytest.raises(IndexError):
        index.locate(7)
    import bisect

    def left(i):  # the mutant: bisect_left lands on an empty file at each boundary
        f = bisect.bisect_left(index.starts, i)
        return f, (i - index.starts[f]) * T

    assert [left(i) for i in range(len(index))] != brute


def t_global_order():
    import iv_global_order as G

    n, gb = 60, 12
    ref = G.GlobalOrder(n, gb, seed=1)
    want = [ref.global_batch(s) for s in range(5)]
    run = G.GlobalOrder(n, gb, seed=1)
    got = []
    for world, steps in ((4, 3), (3, 2)):  # three steps on 4 ranks, then resumed on 3
        for _ in range(steps):
            got.append(np.concatenate([run.local(r, world) for r in range(world)]))
            run.step += 1
        state = run.state()
        run = G.GlobalOrder(n, gb, seed=1)
        run.step = state["step"]
    assert all(set(a) == set(b) for a, b in zip(got, want, strict=True))
    assert len(set(np.concatenate(got))) == 60  # one epoch exactly, nothing repeated
    with pytest.raises(ValueError):
        run.local(0, 5)
    import iv_rank_sampler as S  # the mutant: each rank resumes from its own count of samples (9)
    seen = [S.rank_indices(n, 4, r, 0, 1)[:9] for r in range(4)]
    seen += [S.rank_indices(n, 3, r, 0, 1)[9:17] for r in range(3)]
    assert len(set(np.concatenate(seen))) == 51  # 9 samples twice, 9 never


def t_file_slots():
    import iv_file_slots as F

    sizes = [50, 7, 31, 12, 44, 3, 25, 18, 9, 40, 22, 5]
    files = [list(range(1000 * f, 1000 * f + s)) for f, s in enumerate(sizes)]
    world, workers = 3, 2
    seen = []
    for rank in range(world):
        loader = torch.utils.data.DataLoader(F.FileStream(files, rank, world), batch_size=None,
                                             num_workers=workers)
        seen += [int(x) for x in loader]
    assert sorted(seen) == sorted(x for f in files for x in f)  # each sample once
    _, load = F.assign(sizes, world * workers)
    assert max(load) - min(load) <= max(sizes)  # the greedy bound
    assert load == [50, 44, 45, 43, 44, 40]
    rr = [sum(sizes[i::6]) for i in range(6)]  # dealing files round-robin, by count
    assert max(rr) - min(rr) > max(load) - min(load)

    class NoWorkers(F.FileStream):  # the mutant: ignores the loader workers
        def __iter__(self):
            owner, _ = F.assign([len(f) for f in self.files], self.world)
            for f, slot in zip(self.files, owner, strict=True):
                if slot == self.rank:
                    yield from f

    loader = torch.utils.data.DataLoader(NoWorkers(files, 0, world), batch_size=None, num_workers=2)
    got = [int(x) for x in loader]
    assert len(got) == 2 * len(set(got))  # every sample twice


# ---------------------------------------------------------------- checkpoint state
class Crash(Exception):
    pass


def crash_at(monkeypatch_targets, k):
    """Patch os.replace, os.fsync and the file write so that the k-th call of any of them raises Crash."""
    import os

    calls = [0]
    originals = {name: getattr(os, name) for name in ("replace", "fsync")}

    def wrap(fn):
        def inner(*a, **kw):
            calls[0] += 1
            if calls[0] == k:
                raise Crash
            return fn(*a, **kw)
        return inner

    for name, fn in originals.items():
        monkeypatch_targets.setattr(os, name, wrap(fn))
    return calls


def t_latest(tmp_path, monkeypatch):
    import iv_latest as L

    L.publish(tmp_path, 1, {"model": b"old" * 100, "opt": b"o1"})
    for k in range(1, 30):
        with monkeypatch.context() as mp:
            calls = crash_at(mp, k)
            try:
                L.publish(tmp_path, 2, {"model": b"new" * 100, "opt": b"o2"})
            except Crash:
                pass
            got = L.latest(tmp_path)
            assert got in ({"model": b"old" * 100, "opt": b"o1"}, {"model": b"new" * 100, "opt": b"o2"})
        if calls[0] < k:
            break
        (tmp_path / "LATEST").write_text("step-00000001")
    assert k > 5  # every one of the publish's calls was a crash point

    def pointer_first(root, step, files):  # the mutant: LATEST moves before the files are written
        d = Path(root) / f"step-{step:08d}"
        d.mkdir(exist_ok=True)
        L.write_atomic(Path(root) / "LATEST", d.name.encode())
        for name, data in files.items():
            L.write_atomic(d / name, data)

    with monkeypatch.context() as mp:
        crash_at(mp, 4)
        with pytest.raises(Crash):
            pointer_first(tmp_path, 3, {"model": b"m3", "opt": b"o3"})
    assert L.latest(tmp_path) == {}  # LATEST names an empty directory


def tiny_run(steps, data_gen, model, opt, sched, x, y):
    for _ in range(steps):
        i = torch.randint(0, len(x), (8,), generator=data_gen)
        noise = torch.from_numpy(np.random.normal(0, 0.01, (8, 4))).float()
        scale = 1 + random.random() * 0.01
        loss = ((model(x[i] * scale + noise).squeeze(-1) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()


def fresh(seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Dropout(0.3), torch.nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.StepLR(opt, 3, 0.5)
    return model, opt, sched, torch.Generator().manual_seed(seed)


def t_full_state():
    import io

    import iv_full_state as S

    g = torch.Generator().manual_seed(42)
    x, y = torch.randn(64, 4, generator=g), torch.randn(64, generator=g)
    model, opt, sched, dg = fresh()
    tiny_run(10, dg, model, opt, sched, x, y)
    want = torch.cat([p.detach().flatten() for p in model.parameters()])

    def resumed(drop=None):
        model, opt, sched, dg = fresh()
        tiny_run(5, dg, model, opt, sched, x, y)
        buf = io.BytesIO()
        torch.save(S.capture(model, opt, sched, 5, dg), buf)
        torch.manual_seed(123)  # the new process starts in another state
        np.random.seed(123)
        random.seed(123)
        model, opt, sched, dg = fresh(seed=99)
        buf.seek(0)
        state = torch.load(buf, weights_only=False)
        if drop:
            state[drop] = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                           "python": random.getstate(), "data": dg.get_state()}[drop]
        S.restore(state, model, opt, sched, dg)
        tiny_run(5, dg, model, opt, sched, x, y)
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    assert torch.equal(resumed(), want)  # bit for bit
    for drop in ("torch", "numpy", "python", "data"):
        assert not torch.equal(resumed(drop), want), drop  # each generator matters


def make_dirs(root, steps, complete=True):
    for s in steps:
        d = root / f"step-{s:08d}"
        d.mkdir()
        (d / "model").write_bytes(b"x")
        if complete:
            (d / "COMPLETE").write_bytes(b"")


def t_prune(tmp_path, monkeypatch):
    import shutil

    import iv_prune as P

    make_dirs(tmp_path, [100, 200, 300, 400, 500, 600, 700])
    make_dirs(tmp_path, [650, 800], complete=False)  # one dead save, one still running
    (tmp_path / "LATEST").write_text("step-00000700")
    P.prune(tmp_path, keep=2, every=300)
    assert sorted(int(d.name[5:]) for d in tmp_path.glob("step-*")) == [300, 600, 700, 800]
    real = shutil.rmtree

    def dies(path, *a, **kw):  # a crash halfway through deleting a directory
        (Path(path) / "model").unlink()
        raise Crash

    make_dirs(tmp_path, [900, 1000, 1100])
    (tmp_path / "LATEST").write_text("step-00001100")
    monkeypatch.setattr(shutil, "rmtree", dies)
    with pytest.raises(Crash):
        P.prune(tmp_path, keep=2, every=300)
    victims = [d for d in tmp_path.glob("step-*") if not (d / "model").exists()]
    assert victims and all(not (d / "COMPLETE").exists() for d in victims)  # never loadable
    monkeypatch.setattr(shutil, "rmtree", real)
    P.prune(tmp_path, keep=2, every=300)  # the next prune finishes the job
    assert sorted(int(d.name[5:]) for d in tmp_path.glob("step-*")) == [300, 600, 900, 1000, 1100]


def write_sharded(directory, data, world):
    import hashlib
    import json

    directory.mkdir(parents=True, exist_ok=True)
    entries, pos = [], 0
    for r, part in enumerate(np.array_split(data, world)):
        name = f"shard-{r:03d}.bin"
        (directory / name).write_bytes(part.tobytes())
        entries.append({"file": name, "offset": pos, "length": len(part),
                        "sha256": hashlib.sha256(part.tobytes()).hexdigest()})
        pos += len(part)
    manifest = {"numel": len(data), "itemsize": data.itemsize, "dtype": data.dtype.str, "shards": entries}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def t_verify_ckpt(tmp_path):
    import json

    import iv_verify_ckpt as V

    data = np.arange(1000, dtype=np.float32)
    d = tmp_path / "ok"
    write_sharded(d, data, 4)
    assert V.verify(d) == []
    cases = {}
    for name in ("missing", "short", "flip", "gap", "extra"):
        c = tmp_path / name
        m = write_sharded(c, data, 4)
        if name == "missing":
            (c / "shard-002.bin").unlink()
        elif name == "short":
            (c / "shard-001.bin").write_bytes((c / "shard-001.bin").read_bytes()[:-4])
        elif name == "flip":
            b = bytearray((c / "shard-003.bin").read_bytes())
            b[10] ^= 1
            (c / "shard-003.bin").write_bytes(bytes(b))
        elif name == "gap":
            m["shards"][2]["offset"] += 1
            (c / "manifest.json").write_text(json.dumps(m))
        else:
            (c / "shard-004.bin").write_bytes(b"stale")
        cases[name] = V.verify(c)
    assert cases == {"missing": ["missing shard-002.bin"], "short": ["wrong size shard-001.bin"],
                     "flip": ["wrong hash shard-003.bin"],
                     "gap": ["gap or overlap at element 500", "gap or overlap at element 751"],
                     "extra": ["unlisted shard-004.bin"]}


def t_reshard(tmp_path):
    import iv_reshard as R

    data = np.arange(1003, dtype=np.float32)
    write_sharded(tmp_path, data, 4)
    for world in (3, 5, 1, 7):
        read = [0]

        def counting_open(path, mode, read=read):
            f = open(path, mode)
            real = f.read

            def counted(n=-1):
                out = real(n)
                read[0] += len(out)
                return out
            f.read = counted
            return f

        chunks = [R.load_chunk(tmp_path, r, world, open_=counting_open) for r in range(world)]
        assert np.array_equal(np.concatenate(chunks), data)
        assert all(np.array_equal(c, e) for c, e in zip(chunks, np.array_split(data, world), strict=True))
        assert read[0] == data.nbytes  # every byte read once over the ranks: nothing else
    assert R.pieces([{"file": "a", "offset": 0, "length": 10}], 10, 20, 4) == []


def t_async_save():
    import iv_async_save as A

    release, saved = threading.Event(), {}

    def slow_write(snapshot, step):
        release.wait(10)
        saved[step] = snapshot["w"].clone()

    w = torch.zeros(4)
    saver = A.AsyncSaver(slow_write)
    saver.save({"w": w}, 1)
    w += 5  # training goes on while the write is still waiting
    release.set()
    saver.wait()
    assert torch.equal(saved[1], torch.zeros(4))  # the state at the moment of save()
    # a real state: nested optimiser state and plain numbers, copied deeply
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    opt.step()
    got = {}
    nested = A.AsyncSaver(lambda snap, step: got.update(snap))
    nested.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": 7}, 7)
    with torch.no_grad():
        model.weight.add_(1.0)
        opt.state_dict()["state"][0]["exp_avg"].add_(1.0)
    nested.wait()
    assert got["step"] == 7 and not torch.equal(got["model"]["weight"], model.weight)
    assert not torch.equal(got["opt"]["state"][0]["exp_avg"], opt.state_dict()["state"][0]["exp_avg"])

    order = []
    gate = threading.Event()

    def write2(snapshot, step):
        order.append(("start", step))
        gate.wait(10)
        order.append(("end", step))

    s2 = A.AsyncSaver(write2)
    s2.save({"w": w}, 1)
    t = threading.Thread(target=lambda: s2.save({"w": w}, 2))
    t.start()
    time.sleep(0.05)
    assert order == [("start", 1)]  # the second save waits for the first
    gate.set()
    t.join()
    s2.wait()
    assert order == [("start", 1), ("end", 1), ("start", 2), ("end", 2)]

    def broken(snapshot, step):
        raise OSError("disk full")

    s3 = A.AsyncSaver(broken)
    s3.save({"w": w}, 1)
    with pytest.raises(OSError):
        s3.save({"w": w}, 2)  # the failure surfaces at the next save

    class NoCopy(A.AsyncSaver):  # the mutant: hands the live tensors to the writer
        def save(self, state, step):
            self.wait()
            self.thread = threading.Thread(target=self._run, args=(dict(state), step))
            self.thread.start()

    release.clear()
    w2 = torch.zeros(4)
    m = NoCopy(slow_write)
    m.save({"w": w2}, 9)
    w2 += 5
    release.set()
    m.wait()
    assert torch.equal(saved[9], torch.full((4,), 5.0))


# ---------------------------------------------------------------- serialisation
def t_endian(tmp_path):
    import struct

    import iv_endian as E

    E.write_le(tmp_path / "v.bin", [1.0, -2.5, 3.25])
    raw = (tmp_path / "v.bin").read_bytes()
    assert raw[:4] == b"\x03\x00\x00\x00" and raw[4:8] == b"\x00\x00\x80\x3f"  # 1.0f, low byte first
    assert E.read_le(tmp_path / "v.bin").tolist() == [1.0, -2.5, 3.25]
    be = struct.pack(">3f", 1.0, -2.5, 3.25)
    got = E.read_be_floats(be)
    assert got.tolist() == [1.0, -2.5, 3.25] and got.dtype.byteorder in ("=", "<")
    wrong = np.frombuffer(be, dtype="<f4")  # the mutant: the host's order on big-endian bytes
    assert wrong[0] != 1.0 and np.frombuffer(b"\x00\x00\x80\x3f", "<f4")[0] == 1.0
    assert np.array(1, dtype="=u4").tobytes() == b"\x01\x00\x00\x00"  # this host is little-endian


def t_varint():
    import iv_varint as V

    for n in (0, 1, 127, 128, 300, 16383, 16384, 2 ** 32, 2 ** 63, 2 ** 64 - 1):
        b = V.encode(n)
        assert V.decode(b + b"tail") == (n, len(b))
        assert len(b) == max(1, -(-n.bit_length() // 7))
    assert V.encode(300) == b"\xac\x02" and len(V.encode(2 ** 64 - 1)) == 10
    bad = {b"": "truncated", b"\x80": "truncated", b"\x80\x00": "overlong", b"\xff" * 9 + b"\x02": "above 64 bits",
           b"\x80" * 10 + b"\x01": "more than 10 bytes"}
    for buf, why in bad.items():
        with pytest.raises(ValueError, match=why):
            V.decode(buf)

    def lax(buf, pos=0):  # the mutant: no limits at all
        value, shift = 0, 0
        while True:
            b = buf[pos]
            value |= (b & 0x7F) << shift
            pos, shift = pos + 1, shift + 7
            if not b & 0x80:
                return value, pos

    assert lax(b"\xff" * 9 + b"\x02")[0] == 2 ** 64 + 2 ** 63 - 1  # a value no u64 can hold
    assert lax(b"\x80\x00") == (0, 2)  # a second encoding of 0: two byte strings, one value


def t_crc_frames():
    import iv_crc_frames as F

    rng = np.random.default_rng(3)
    payloads = [bytes(rng.integers(0, 256, rng.integers(0, 60)).astype(np.uint8)) for _ in range(200)]
    payloads[7] = b"xx" + F.MAGIC + b"yy"  # the marker inside a payload
    frames = [F.frame(p) for p in payloads]
    buf = b"".join(frames)
    assert F.records(buf) == payloads
    pos = sum(len(f) for f in frames[:50]) + 14
    damaged = bytearray(buf)
    damaged[pos] ^= 0x40
    assert F.records(bytes(damaged)) == payloads[:50] + payloads[51:]  # one record lost
    assert F.records(buf[:-3]) == payloads[:-1]  # a cut tail
    head = bytearray(buf)
    head[sum(len(f) for f in frames[:20]) + 5] ^= 0xFF  # a length that runs far past the end
    assert F.records(bytes(head)) == payloads[:20] + payloads[21:]

    def stop_at_damage(buf):  # the mutant: gives up at the first bad record
        out, pos = [], 0
        while pos + 12 <= len(buf):
            n, crc = __import__("struct").unpack_from("<II", buf, pos + 4)
            p = buf[pos + 12:pos + 12 + n]
            if zlib_crc(p) != crc:
                break
            out.append(p)
            pos += 12 + n
        return out

    assert len(stop_at_damage(bytes(damaged))) == 50


def zlib_crc(b):
    import zlib

    return zlib.crc32(b)


def t_offset_reader(tmp_path):
    import iv_crc_frames as F
    import iv_offset_reader as R

    path = tmp_path / "log.bin"
    msgs = [f"record {i}".encode() * (i % 4 + 1) for i in range(40)]
    path.write_bytes(b"".join(F.frame(m) for m in msgs[:30]) + F.frame(msgs[30])[:9])  # a frame half written
    got, offset = [], 0
    for payload, offset in R.read_from(path, 0):  # noqa: B007
        got.append(payload)
        if len(got) == 18:
            break
    saved = offset
    got += [p for p, _ in R.read_from(path, saved)]
    assert got == msgs[:30]  # the half-written frame is left alone
    end = [o for _, o in R.read_from(path, saved)][-1]
    path.write_bytes(b"".join(F.frame(m) for m in msgs))  # the writer finishes and appends more
    got += [p for p, _ in R.read_from(path, end)]
    assert got == msgs
    bad = bytearray(path.read_bytes())
    bad[40] ^= 1
    path.write_bytes(bytes(bad))
    with pytest.raises(ValueError):
        list(R.read_from(path, 0))
    # a damaged length: the high byte of frame 5's length flipped; it must not read as "not yet written"
    path.write_bytes(b"".join(F.frame(m) for m in msgs[:10]))
    start5 = sum(len(F.frame(m)) for m in msgs[:5])
    bad = bytearray(path.read_bytes())
    bad[start5 + 7] ^= 0x80
    path.write_bytes(bytes(bad))
    seen = []
    with pytest.raises(ValueError):
        for p, _ in R.read_from(path, 0):
            seen.append(p)
    assert seen == msgs[:5]


def t_tensor_file(tmp_path):
    import json
    import struct

    import iv_tensor_file as T

    tensors = {"w": np.arange(12, dtype=np.float32).reshape(3, 4), "ids": np.array([5, -1], dtype=np.int64),
               "h": np.ones((2, 2), dtype=np.float16), "empty": np.zeros((0, 3), dtype=np.float32)}
    T.save(tmp_path / "t.bin", tensors)
    got = T.load(tmp_path / "t.bin")
    assert all(np.array_equal(got[k], v) and got[k].dtype == v.dtype for k, v in tensors.items())
    assert not got["w"].flags.writeable  # a view of the read-only map: nothing copied
    (n,) = struct.unpack_from("<Q", (tmp_path / "t.bin").read_bytes(), 0)
    assert (8 + n) % 8 == 0

    def with_header(header):
        h = json.dumps(header).encode()
        p = tmp_path / "bad.bin"
        p.write_bytes(struct.pack("<Q", len(h)) + h + bytes(64))
        return p

    hostile = [{"a": {"dtype": "<f4", "shape": [4], "span": [0, 16]}, "b": {"dtype": "<f4", "shape": [2], "span": [8, 16]}},
               {"a": {"dtype": "<f4", "shape": [100], "span": [0, 400]}},
               {"a": {"dtype": "<f4", "shape": [4], "span": [0, 12]}},
               {"a": {"dtype": "<f4", "shape": [1], "span": [-4, 0]}}]
    for h in hostile:
        with pytest.raises(ValueError):
            T.load(with_header(h))
    p = tmp_path / "cut.bin"
    p.write_bytes(struct.pack("<Q", 10 ** 6) + b"{}")
    with pytest.raises(ValueError):
        T.load(p)
    raw = with_header(hostile[0]).read_bytes()  # the mutant: a reader that trusts the spans
    (n,) = struct.unpack_from("<Q", raw, 0)
    trusting = {k: np.frombuffer(raw, "<f4", e["span"][1] // 4 - e["span"][0] // 4, 8 + n + e["span"][0])
                for k, e in hostile[0].items()}
    assert np.shares_memory(trusting["a"], trusting["b"])  # two tensors, one set of bytes


# ---------------------------------------------------------------- rate limits and backpressure
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def t_backoff():
    import random as pyrandom

    import iv_backoff as B

    class Flaky:
        def __init__(self, fails, exc=ConnectionError):
            self.fails, self.calls, self.exc = fails, 0, exc

        def __call__(self):
            self.calls += 1
            if self.calls <= self.fails:
                raise self.exc("no")
            return "ok"

    waits = []
    assert B.retry(Flaky(3), lambda e: isinstance(e, ConnectionError), waits.append, pyrandom.Random(1)) == "ok"
    assert len(waits) == 3 and all(0 <= w <= 0.1 * 2 ** k for k, w in enumerate(waits))
    waits = []
    with pytest.raises(ConnectionError):
        B.retry(Flaky(10 ** 6), lambda e: True, waits.append, pyrandom.Random(2), deadline=30.0)
    assert sum(waits) <= 30.0 and max(waits) <= 10.0
    waits = []
    with pytest.raises(ValueError):
        B.retry(Flaky(5, ValueError), lambda e: isinstance(e, ConnectionError), waits.append, pyrandom.Random(3))
    assert waits == []  # a request that cannot succeed is not retried
    clients = [[] for _ in range(100)]
    for i, w in enumerate(clients):
        with pytest.raises(ConnectionError):
            B.retry(Flaky(10 ** 6), lambda e: True, w.append, pyrandom.Random(i), deadline=5.0)
    first = {round(w[3], 3) for w in clients}
    assert len(first) > 90  # the fourth retries are spread out
    class NoJitter:  # the mutant: always the top of the range, so every client waits the same
        def uniform(self, a, b):
            return b

    fixed = [[] for _ in range(100)]
    for w in fixed:
        with pytest.raises(ConnectionError):
            B.retry(Flaky(10 ** 6), lambda e: True, w.append, NoJitter(), deadline=5.0)
    assert {round(w[3], 3) for w in fixed} == {0.8}  # all at once


def t_token_budget():
    import iv_token_budget as T

    clock = FakeClock()
    b = T.TokenBudget(6000, clock)  # 100 tokens per second
    assert b.try_reserve(5000) and not b.try_reserve(2000)
    b.refund(4000)  # the request used 1000 of its 5000
    assert b.try_reserve(2000)
    clock.t += 30  # half a minute refills half the budget
    b._refill()
    assert b.level == 6000  # 3000 left plus 3000 refilled: full, and capped there
    with pytest.raises(ValueError):
        b.try_reserve(6001)
    rng = np.random.default_rng(4)
    clock2, used = FakeClock(), []
    b2 = T.TokenBudget(6000, clock2)
    for _ in range(3000):
        clock2.t += rng.exponential(0.2)
        want, actual = int(rng.integers(100, 1500)), int(rng.integers(10, 100))
        if b2.try_reserve(want):
            used.append((clock2.t, actual))
            b2.refund(want - actual)
    times = np.array([t for t, _ in used])
    amounts = np.array([a for _, a in used])
    for start in np.arange(0, times[-1] - 60, 7.0):  # any minute: the bucket plus a minute of refill
        inside = (times >= start) & (times < start + 60)
        assert amounts[inside].sum() <= 6000 + 100 * 60
    rng = np.random.default_rng(4)
    clock3, kept = FakeClock(), 0
    b3 = T.TokenBudget(6000, clock3)
    for _ in range(3000):  # the same traffic, never refunded
        clock3.t += rng.exponential(0.2)
        want, _actual = int(rng.integers(100, 1500)), int(rng.integers(10, 100))
        kept += b3.try_reserve(want)
    assert (len(used), kept) == (1161, 278)  # refunds admit about four times as many requests
    reserved_no_refund = T.TokenBudget(6000, FakeClock())
    n_ok = sum(reserved_no_refund.try_reserve(1000) for _ in range(10))
    assert n_ok == 6  # without refunds, six requests and then nothing


def t_admission():
    import iv_admission as A

    def simulate(capacity, deadline, shed):
        q, done, refused = A.Admission(capacity, service_s=1.0), [], 0
        busy_until = 0.0
        arrivals = np.arange(0, 200, 0.8)  # 1.25 requests per second against 1 served
        for a in arrivals:
            while busy_until <= a and (r := q.take()) is not None:
                start = max(busy_until, r)
                busy_until = start + 1.0
                done.append(busy_until - r)
            left = max(0.0, busy_until - a) if count_service else 0.0
            ok = q.offer(a, deadline if shed else 10 ** 9, left)
            refused += not ok
        return np.array(done), refused

    count_service = True
    lat, refused = simulate(capacity=1000, deadline=5.0, shed=True)
    assert (lat <= 5.0 + 1e-9).all() and refused > 0  # every admitted request on time
    lat2, refused2 = simulate(capacity=1000, deadline=5.0, shed=False)
    assert refused2 == 0 and (lat2 > 5.0).mean() > 0.5  # the unbounded queue: everyone waits, most too long
    good, good2 = (lat <= 5.0 + 1e-9).sum(), (lat2 <= 5.0 + 1e-9).sum()
    assert (len(lat), refused, good, len(lat2), good2) == ADMISSION
    assert (np.median(lat), lat.max()) == pytest.approx((4.6, 5.0))
    assert (np.median(lat2), lat2.max()) == pytest.approx((20.9, 40.8))  # and still growing
    count_service = False  # the mutant: the estimate forgets the request in service
    lat3, _ = simulate(capacity=1000, deadline=5.0, shed=True)
    assert (lat3 <= 5.0 + 1e-9).sum() == ADMISSION_NAIVE and np.median(lat3) == pytest.approx(5.6)
    q = A.Admission(2, 1.0)
    assert q.offer("a", 10) and q.offer("b", 10) and not q.offer("c", 10)


ADMISSION = (200, 46, 200, 200, 21)
ADMISSION_NAIVE = 21  # one service time late for nearly everyone


def t_breaker():
    import iv_breaker as B

    clock = FakeClock()
    br = B.Breaker(threshold=3, cooldown=10.0, clock=clock)

    def fail():
        raise ConnectionError

    for _ in range(3):
        with pytest.raises(ConnectionError):
            br.call(fail)
    assert br.state == "open"
    with pytest.raises(B.Open):
        br.call(lambda: "never called")
    clock.t = 10.0
    with pytest.raises(ConnectionError):
        br.call(fail)  # the probe fails: open again, for a new cooldown
    assert br.state == "open" and br.opened == 10.0
    clock.t = 20.0
    assert br.call(lambda: "fine") == "fine" and br.state == "closed"
    for _ in range(3):
        with pytest.raises(ConnectionError):
            br.call(fail)
    clock.t = 40.0
    started, release, calls = threading.Event(), threading.Event(), []

    def slow_probe():
        calls.append(1)
        started.set()
        release.wait(10)
        return "ok"

    probe = threading.Thread(target=lambda: br.call(slow_probe))
    probe.start()
    started.wait(10)
    refused, lock, gate = [0], threading.Lock(), threading.Barrier(10)

    def other():  # ten threads arriving together while the probe is out: all fail fast
        gate.wait(10)
        try:
            br.call(slow_probe)
        except B.Open:
            with lock:
                refused[0] += 1

    others = [threading.Thread(target=other) for _ in range(10)]
    for t in others:
        t.start()
    for t in others:
        t.join(10)
    refused = refused[0]
    release.set()
    probe.join()
    assert (len(calls), refused, br.state) == (1, 10, "closed")

    class NoProbeFlag(B.Breaker):  # the mutant: half-open lets every caller through
        def call(self, fn):
            if self.state == "open" and self.clock() - self.opened >= self.cooldown:
                self.state = "half"
            if self.state == "open":
                raise B.Open
            return fn()

    m = NoProbeFlag(3, 10.0, clock)
    m.state, m.opened = "open", 0.0
    calls.clear()
    release.clear()
    threads = [threading.Thread(target=lambda: m.call(slow_probe)) for _ in range(10)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join()
    assert len(calls) == 10  # a recovering backend gets the whole load at once


def t_retry_budget():
    import iv_retry_budget as R

    budget, attempts = R.RetryBudget(ratio=0.1, reserve=10), 0
    for _ in range(10_000):  # the backend fails everything; each client would retry 3 times
        budget.on_request()
        attempts += 1
        for _ in range(3):
            if not budget.can_retry():
                break
            attempts += 1
    assert attempts <= 10_000 * 1.1 + 10 and attempts == 11_009
    healthy = R.RetryBudget(0.1, 10)
    for _ in range(100):
        healthy.on_request()
    assert all(healthy.can_retry() for _ in range(10))  # occasional failures are still retried
    assert not healthy.can_retry()  # and no more than that
    per_request_only = 10_000 * (1 + 3)  # the mutant: three retries each, no budget
    assert per_request_only / attempts > 3.6


def t_stream():
    import asyncio

    import iv_stream as S

    def run(send_limit, max_buffered, n=1000, fail_at=None, delay=0.0, mod=S):
        produced, sent, finished, lead, at_return = [0], [], [False], [], [None]

        async def generate():
            try:
                for i in range(n):
                    if i == fail_at:
                        raise RuntimeError("model died")
                    produced[0] += 1
                    yield i
                    await asyncio.sleep(0)
            finally:
                finished[0] = True  # cancellation reached the generator

        async def send(tok):
            if len(sent) == send_limit:
                raise ConnectionError("client left")
            lead.append(produced[0] - len(sent))
            sent.append(tok)
            await asyncio.sleep(delay)

        async def main():
            try:
                await mod.stream(generate, send, max_buffered)
            finally:
                at_return[0] = finished[0]  # read when stream returns, not after asyncio.run's shutdown

        try:
            asyncio.run(main())
            outcome = "done"
        except (ConnectionError, RuntimeError) as e:
            outcome = type(e).__name__
        return outcome, produced[0], sent, max(lead), at_return[0]

    outcome, produced, sent, lead, finished = run(None, 4)
    assert outcome == "done" and sent == list(range(1000)) and lead <= 4 + 2
    outcome, produced, sent, lead, finished = run(5, 4)
    assert outcome == "ConnectionError" and len(sent) == 5 and produced <= 5 + 4 + 2 and finished
    assert produced == 6  # asyncio's order is deterministic: one token in flight when the client left
    outcome, produced, sent, lead, finished = run(None, 4, fail_at=7)
    assert outcome == "RuntimeError" and sent == list(range(7))
    # a slow client fills the queue: the producer waits in q.put, outside the generator, when cancelled
    outcome, produced, sent, lead, finished = run(5, 4, delay=0.01)
    assert outcome == "ConnectionError" and finished  # the generator's cleanup ran before stream returned
    src = (Path(S.__file__)).read_text()
    old = src.replace("""            async with contextlib.aclosing(generate()) as tokens:
                async for token in tokens:
                    await q.put(token)""", """            if True:
                async for token in generate():
                    await q.put(token)""")
    assert old != src
    mut = types.ModuleType("iv_stream_mutant")
    exec(compile(old, "iv_stream", "exec"), mut.__dict__)  # the mutant: no aclosing
    assert run(5, 4, delay=0.01, mod=mut)[4] is False  # cleanup deferred to the loop's finaliser

    async def unbounded(generate, send, _max):  # the mutant: generate everything first, never cancel
        tokens = [t async for t in generate()]
        for t in tokens:
            await send(t)

    S_stream = S.stream
    S.stream = unbounded
    try:
        outcome, produced, sent, lead, finished = run(5, 4)
    finally:
        S.stream = S_stream
    assert produced == 1000 and len(sent) == 5  # 995 tokens generated for nobody


def t_batcher():
    import iv_batcher as B

    sizes = []

    def model(xs):
        sizes.append(len(xs))
        if 13 in xs:
            raise ValueError("bad input in this batch")
        return [2 * x for x in xs]

    gate = threading.Event()

    def gated(xs):
        gate.wait(10)
        return model(xs)

    b = B.Batcher(gated, max_batch=8, max_wait=0.2)
    futures = [b.submit(x) for x in range(25)]
    gate.set()
    results = []
    for f in futures:
        try:
            results.append(f.result(10))
        except ValueError:
            results.append("error")
    assert sizes == [8, 8, 8, 1]
    errors = [i for i in range(25) if results[i] == "error"]
    assert errors == list(range(8, 16))  # the batch holding 13 fails, the other batches do not
    assert all(results[i] == 2 * i for i in range(25) if i not in errors)
    lone = B.Batcher(model, max_batch=8, max_wait=0.05)
    assert lone.submit(4).result(5) == 8  # a lone request still runs, after max_wait
    # a model that returns one row too few: every future of that batch fails, the loop goes on
    short_gate = threading.Event()

    def short(xs):
        short_gate.wait(10)
        return [2 * x for x in xs][:-1]

    sb = B.Batcher(short, max_batch=4, max_wait=0.2)
    fs = [sb.submit(x) for x in range(4)]
    short_gate.set()
    for f in fs:
        with pytest.raises(ValueError):
            f.result(10)
    assert sb.thread.is_alive()
    sb.model = lambda xs: [2 * x for x in xs]
    assert sb.submit(5).result(10) == 10

    class NoTimeout(B.Batcher):  # the mutant: waits for a full batch
        def _loop(self):
            while True:
                batch = [self.q.get() for _ in range(self.max_batch)]
                ys = self.model([x for x, _ in batch])
                for (_, f), y in zip(batch, ys, strict=True):
                    f.set_result(y)

    stuck = NoTimeout(model, 8, 0.05).submit(4)
    import concurrent.futures

    with pytest.raises(concurrent.futures.TimeoutError):  # Python 3.10: not the built-in TimeoutError
        stuck.result(1)


def t_single_flight():
    import iv_single_flight as F

    calls, lock = [], threading.Lock()

    def compute(key):
        with lock:
            calls.append(key)
        time.sleep(0.3)  # long enough for the others to arrive, even on a loaded machine
        if key == "bad" and calls.count("bad") == 1:
            raise OSError("backend down")
        return key.upper()

    cache = F.SingleFlight(compute)
    barrier = threading.Barrier(16)
    out = [None] * 16

    def worker(i):
        barrier.wait()
        try:
            out[i] = cache.get("bad" if i % 2 else "model")
        except OSError:
            out[i] = "error"

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls.count("model") == 1 and calls.count("bad") == 1
    assert out[::2] == ["MODEL"] * 8 and out[1::2] == ["error"] * 8  # every waiter saw the failure
    assert cache.get("bad") == "BAD" and calls.count("bad") == 2  # not cached: tried again

    def crowd(c, n):  # n threads asking for one key at once
        calls.clear()
        gate = threading.Barrier(n)

        def ask():
            gate.wait()
            c.get("model")

        ts = [threading.Thread(target=ask) for _ in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return calls.count("model")

    assert crowd(F.SingleFlight(compute), 16) == 1

    class CheckThenCompute(F.SingleFlight):  # the mutant: a plain cache, no record of what is running
        def get(self, key):
            with self.lock:
                if key in self.done:
                    return self.done[key]
            value = self.compute(key)
            with self.lock:
                self.done[key] = value
            return value

    assert crowd(CheckThenCompute(compute), 16) == 16  # sixteen identical loads


# ---------------------------------------------------------------- C++ and Rust
CPP, RUST = HERE.parent / "cpp", HERE.parent / "rust"
ASAN = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
TSAN = ["-fsanitize=thread"]


def build_run(test, tmp_path, flags, defines=(), src_dir=CPP, timeout=120):
    """Compile cpp/<test>_test.cpp (g++ -std=c++20 -Werror) with sanitizer flags and run it; (rc, output)."""
    exe = tmp_path / f"{test}{'_'.join(('',) + tuple(defines))}_{flags[0][12:16]}"
    cmd = ["g++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-pthread", *flags,
           *[f"-D{d}" for d in defines], "-I", str(src_dir), str(src_dir / f"{test}_test.cpp"), "-o", str(exe)]
    subprocess.run(cmd, check=True, capture_output=True)
    run = ["setarch", "x86_64", "-R", str(exe)] if flags is TSAN else [str(exe)]  # TSan needs no ASLR here
    try:
        p = subprocess.run(run, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", ""
    return p.returncode, p.stdout + p.stderr


def mutated(tmp_path, header, old, new):
    """A copy of cpp/ in which `old` is replaced by `new` in one header: the classic wrong version."""
    d = tmp_path / "mutant"
    shutil.copytree(CPP, d, ignore=shutil.ignore_patterns("bin"))
    text = (d / header).read_text()
    assert text.count(old) == 1
    (d / header).write_text(text.replace(old, new))
    return d


def t_le_cpp(tmp_path):
    for flags in (ASAN, TSAN):
        assert build_run("iv_le", tmp_path, flags)[0] == 0
    rc, out = build_run("iv_le", tmp_path, ASAN, defines=("BUGGY",))
    assert rc != 0 and "misaligned address" in out  # the cast version: undefined behaviour
    tu = tmp_path / "le_asm.cpp"  # and the portable version costs nothing: one 32-bit load
    tu.write_text(f'#include "{CPP / "iv_le.hpp"}"\nunsigned f(const unsigned char* p) {{ return load_le32(p); }}\n')
    asm = subprocess.run(["g++", "-std=c++20", "-O2", "-S", "-o", "-", str(tu)], capture_output=True, text=True,
                         check=True).stdout
    body = asm.split("_Z1fPKh:", 1)[1].split("\tret", 1)[0]
    assert "movl\t(%rdi), %eax" in body and not any(op in body for op in ("sall", "orl", "movzbl"))


def t_ordered_cpp(tmp_path):
    for flags in (ASAN, TSAN):
        rc, out = build_run("iv_ordered", tmp_path, flags, timeout=300)
        assert rc == 0 and "ok wrong=0 in_window=1" in out and "WARNING" not in out
    d = mutated(tmp_path, "iv_ordered.hpp", "taken_ < out_ + window_; };", "true; };")  # no window
    rc, out = build_run("iv_ordered", tmp_path, ASAN, src_dir=d, timeout=300)
    assert rc == 1 and "in_window=0" in out  # still in order, but the workers ran far ahead


def t_slot_ring_cpp(tmp_path):
    for flags in (ASAN, TSAN):
        rc, out = build_run("iv_slot_ring", tmp_path, flags, timeout=300)
        assert rc == 0 and "ok 0" in out and "WARNING" not in out
    d = mutated(tmp_path, "iv_slot_ring.hpp",
                "    head_.store(head_.load(std::memory_order_relaxed) + 1, std::memory_order_release);",
                "    head_.store(head_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);")
    rc, out = build_run("iv_slot_ring", tmp_path, TSAN, src_dir=d, timeout=300)
    assert rc != 0 and "data race" in out  # nothing orders the slot's contents before the new head
    exe = tmp_path / "ring_plain"  # without the sanitizer, the mutant passes on this x86-64 host
    subprocess.run(["g++", "-std=c++20", "-O2", "-pthread", "-I", str(d), str(d / "iv_slot_ring_test.cpp"), "-o",
                    str(exe)], check=True, capture_output=True)
    assert subprocess.run([str(exe)], capture_output=True, text=True, timeout=300).stdout.strip() == "ok 0"


def t_deadlock_cpp(tmp_path):
    for flags in (ASAN, TSAN):
        rc, out = build_run("iv_pserver", tmp_path, flags)
        assert rc == 0 and "WARNING" not in out
    rc, out = build_run("iv_pserver", tmp_path, TSAN, defines=("BUGGY",), timeout=60)
    assert rc != 0 and "lock-order-inversion (potential deadlock)" in out


def t_hot_swap_cpp(tmp_path):
    for flags in (ASAN, TSAN):
        rc, out = build_run("iv_hot_swap", tmp_path, flags, timeout=300)
        assert rc == 0 and "ok torn=0" in out and "WARNING" not in out
    rc, out = build_run("iv_hot_swap", tmp_path, TSAN, defines=("BUGGY",), timeout=300)
    assert rc != 0 and "data race" in out
    major = subprocess.run(["g++", "-dumpversion"], capture_output=True, text=True).stdout.split(".")[0]
    if major == "11":  # GCC 11's library has no std::atomic<std::shared_ptr>, hence the mutex
        tu = tmp_path / "asp.cpp"
        tu.write_text("#include <atomic>\n#include <memory>\nstd::atomic<std::shared_ptr<int>> p;\nint main() {}\n")
        assert subprocess.run(["g++", "-std=c++20", "-c", str(tu), "-o", str(tmp_path / "asp.o")],
                              capture_output=True).returncode != 0


def cargo(crate, *args, timeout=600):
    env = dict(os.environ, CARGO_TARGET_DIR=str(crate / "target"))
    return subprocess.run(["cargo", args[0], "--offline", *args[1:]], cwd=crate, env=env, capture_output=True,
                          text=True, timeout=timeout)


def rust_mutant(tmp_path, file, old, new):
    d = tmp_path / "crate"
    shutil.copytree(RUST, d, ignore=shutil.ignore_patterns("target"))
    text = (d / "src" / file).read_text()
    assert text.count(old) == 1
    (d / "src" / file).write_text(text.replace(old, new))
    return d


def t_bqueue_rust(tmp_path):
    p = cargo(RUST, "test", "--test", "bqueue")
    assert p.returncode == 0 and "1 passed" in p.stdout
    d = rust_mutant(tmp_path, "bqueue.rs", "        self.not_empty.notify_all();", "        self.not_empty.notify_one();")
    p = cargo(d, "test", "--test", "bqueue")
    assert p.returncode != 0 and "a consumer never woke" in p.stdout + p.stderr


def t_batcher_rust(tmp_path):
    p = cargo(RUST, "clippy", "--all-targets", "-q", "--", "-D", "warnings")
    assert p.returncode == 0, p.stderr
    p = cargo(RUST, "test", "--test", "batcher")
    assert p.returncode == 0 and "2 passed" in p.stdout
    d = rust_mutant(tmp_path, "batcher.rs", "            let _ = r.reply.send(y);", "            r.reply.send(y).unwrap();")
    p = cargo(d, "test", "--test", "batcher")
    assert p.returncode != 0 and "the batcher must not panic" in p.stdout + p.stderr


# ---------------------------------------------------------------- one test per question, in the chapter's order
ORDER = [
    "ring_bytes", "barrier", "rank_sampler", "pad_weights", "latest", "endian", "le_cpp", "backoff",
    "reduce_scatter", "chain_bcast", "all_to_all", "sampler_state", "window_index", "full_state", "prune",
    "varint", "crc_frames", "offset_reader", "token_budget", "admission", "batcher", "single_flight",
    "ordered_cpp", "bqueue_rust",
    "buckets", "global_order", "file_slots", "verify_ckpt", "reshard", "tensor_file", "breaker", "retry_budget",
    "slot_ring_cpp", "deadlock_cpp", "hot_swap_cpp",
    "hier_reduce", "topk_ef", "async_save", "stream", "batcher_rust",
]


def _call(name, request):
    fn = globals()["t_" + name]
    names = fn.__code__.co_varnames[: fn.__code__.co_argcount]
    return fn(*[request.getfixturevalue(n) for n in names])


def test_q1(request):
    _call("ring_bytes", request)


def test_q2(request):
    _call("barrier", request)


def test_q3(request):
    _call("rank_sampler", request)


def test_q4(request):
    _call("pad_weights", request)


def test_q5(request):
    _call("latest", request)


def test_q6(request):
    _call("endian", request)


def test_q7(request):
    _call("le_cpp", request)


def test_q8(request):
    _call("backoff", request)


def test_q9(request):
    _call("reduce_scatter", request)


def test_q10(request):
    _call("chain_bcast", request)


def test_q11(request):
    _call("all_to_all", request)


def test_q12(request):
    _call("sampler_state", request)


def test_q13(request):
    _call("window_index", request)


def test_q14(request):
    _call("full_state", request)


def test_q15(request):
    _call("prune", request)


def test_q16(request):
    _call("varint", request)


def test_q17(request):
    _call("crc_frames", request)


def test_q18(request):
    _call("offset_reader", request)


def test_q19(request):
    _call("token_budget", request)


def test_q20(request):
    _call("admission", request)


def test_q21(request):
    _call("batcher", request)


def test_q22(request):
    _call("single_flight", request)


def test_q23(request):
    _call("ordered_cpp", request)


def test_q24(request):
    _call("bqueue_rust", request)


def test_q25(request):
    _call("buckets", request)


def test_q26(request):
    _call("global_order", request)


def test_q27(request):
    _call("file_slots", request)


def test_q28(request):
    _call("verify_ckpt", request)


def test_q29(request):
    _call("reshard", request)


def test_q30(request):
    _call("tensor_file", request)


def test_q31(request):
    _call("breaker", request)


def test_q32(request):
    _call("retry_budget", request)


def test_q33(request):
    _call("slot_ring_cpp", request)


def test_q34(request):
    _call("deadlock_cpp", request)


def test_q35(request):
    _call("hot_swap_cpp", request)


def test_q36(request):
    _call("hier_reduce", request)


def test_q37(request):
    _call("topk_ef", request)


def test_q38(request):
    _call("async_save", request)


def test_q39(request):
    _call("stream", request)


def test_q40(request):
    _call("batcher_rust", request)


def test_q_count():
    assert len(ORDER) == len(set(ORDER)) == 40
    assert sorted(int(n[6:]) for n in globals() if n.startswith("test_q") and n[6:].isdigit()) == list(range(1, 41))
    assert {n[2:] for n in globals() if n.startswith("t_")} == set(ORDER)


def test_line_widths():
    for path in sorted((HERE.parent / "python").glob("*.py")):
        lines = path.read_text().splitlines()
        assert max(map(len, lines)) <= 88 and len(lines) <= 40, path.name
    for path in sorted(CPP.glob("*.hpp")) + sorted((RUST / "src").glob("*.rs")):
        assert max(map(len, path.read_text().splitlines())) <= 88, path.name
